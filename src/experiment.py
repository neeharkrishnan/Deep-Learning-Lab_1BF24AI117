"""Run controlled configurations and write their artifacts."""
import pandas as pd
import torch

from src.dataset import prepare_data
from src.models import MLP
from src.report import write_report
from src.train import evaluate, fit
from src.utils import choose_device, plot_curves, seed_everything


def run(args, name, configurations, *, regularization=False):
    output = args.output_dir
    for folder in ("plots", "checkpoints"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    failure = output / f"{name}_failure.txt"
    try:
        run_configurations(args, name, configurations, regularization)
    except Exception as error:
        failure.write_text(f"{type(error).__name__}: {error}\n")
        raise
    else:
        failure.unlink(missing_ok=True)
    finally:
        write_report(output)


def run_configurations(args, name, configurations, regularization):
    output = args.output_dir
    device = choose_device(args.device, sample_updates=name == "01_gradient_descent")
    torch.set_num_threads(args.threads)
    budget = args.reg_epochs if regularization else args.epochs
    summaries, histories = [], []
    selected = None
    for config in configurations:
        seed_everything()
        label = config["label"]
        batch_size = config.get("batch_size", args.batch_size)
        loaders = prepare_data(args, batch_size, regularization, config.get("augment", False))
        model = config.get("model", MLP)().to(device)
        optimizer = config["optimizer"](model.parameters())
        scheduler = config["scheduler"](optimizer) if "scheduler" in config else None
        history, best_epoch, seconds = fit(model, optimizer, loaders, device, budget,
                                           scheduler, config.get("patience"))
        histories.extend(dict(configuration=label, **entry) for entry in history)
        final, best = history[-1], history[best_epoch - 1]
        row = dict(configuration=label, device=str(device), train_size=len(loaders[0].dataset),
                   val_size=args.val_size, batch_size=batch_size, epochs_budget=budget,
                   epochs_run=len(history), best_epoch=best_epoch, updates=final["updates"],
                   parameters=sum(p.numel() for p in model.parameters()), runtime_seconds=seconds,
                   initial_lr=history[0]["learning_rate"], final_lr=final["learning_rate"],
                   selected_val_loss=best["val_loss"], selected_val_accuracy=best["val_accuracy"])
        for field in ("train_loss", "train_accuracy", "val_loss", "val_accuracy",
                      "accuracy_gap", "loss_gap"):
            row[f"final_{field}"] = final[field]
        summaries.append(row)
        checkpoint = output / "checkpoints" / f"{name}_{label.lower().replace(' ', '_')}.pt"
        torch.save(dict(configuration=label, epoch=best_epoch,
                        model_state_dict={key: value.cpu() for key, value in model.state_dict().items()}),
                   checkpoint)
        if selected is None or row["selected_val_loss"] < selected[0]["selected_val_loss"]:
            selected = (row, model, loaders[3])
        print(f"{name} | {label} | {device} | {seconds:.2f}s | "
              f"final val loss {final['val_loss']:.4f}, accuracy {final['val_accuracy']:.2%}",
              flush=True)

    row, model, test = selected
    test_loss, test_accuracy = evaluate(model, test, device)
    pd.DataFrame([dict(configuration=row["configuration"], best_epoch=row["best_epoch"],
                       test_size=len(test.dataset), test_loss=test_loss,
                       test_accuracy=test_accuracy)]).to_csv(output / f"{name}_test.csv", index=False)
    print(f"Selected {row['configuration']} at epoch {row['best_epoch']} | "
          f"test loss {test_loss:.4f}, accuracy {test_accuracy:.2%}", flush=True)
    history = pd.DataFrame(histories)
    history.to_csv(output / f"{name}_history.csv", index=False)
    pd.DataFrame(summaries).to_csv(output / f"{name}_comparison.csv", index=False)
    for metric in ("loss", "accuracy"):
        plot_curves(history, output / "plots" / f"{name}_{metric}.png",
                    [(f"Training {metric}", [(f"train_{metric}", "-")]),
                     (f"Validation {metric}", [(f"val_{metric}", "-")])])
    if name == "03_learning_rates":
        plot_curves(history, output / "plots" / f"{name}_schedule.png",
                    [("Learning rate used for updates", [("learning_rate", "-o")])])
    if regularization:
        plot_curves(history, output / "plots" / f"{name}_gaps.png",
                    [("Training minus validation accuracy", [("accuracy_gap", "-")]),
                     ("Validation minus training loss", [("loss_gap", "-")])])
        pd.DataFrame([item for item in summaries if item["configuration"] == "Early stopping"]
                     ).to_csv(output / f"{name}_early_stopping.csv", index=False)
