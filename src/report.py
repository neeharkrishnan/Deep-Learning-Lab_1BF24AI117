"""Generate the observations report from saved experiment tables."""
import pandas as pd

from src.utils import ROOT

EXPERIMENTS = {
    "01_gradient_descent": (
        "Gradient descent",
        "Compare update frequency while holding SGD at a learning rate of 0.01.",
        "Batch averages all training gradients before updating. Stochastic updates after every "
        "image, exposing the weights to noisier gradients. Mini-batch averages a subset. "
        "Equal epoch counts therefore give different update budgets.",
    ),
    "02_optimizers": (
        "Optimizers",
        "Compare SGD (0.05), momentum SGD (0.03, momentum 0.9), Adam (0.001), "
        "and RMSprop (0.0005) at constant learning rates.",
        "Momentum accumulates a running update direction. Adam and RMSprop adapt step sizes "
        "using gradient statistics. The measured ranking applies to these learning rates.",
    ),
    "03_learning_rates": (
        "Learning rates",
        "Compare Adam at constant 0.001 with Adam and StepLR, starting at 0.001.",
        "StepLR multiplies the rate by 0.3 after each interval of half the epoch budget "
        "(rounded down, with a minimum interval of one epoch).",
    ),
    "04_regularization": (
        "Regularization and early stopping",
        "Use a small training subset and a width-512 MLP to compare the baseline, dropout "
        "(0.4), L2 (weight decay 0.001), affine augmentation, and validation-loss early stopping.",
        "Dropout randomly disables activations during training. L2 penalizes large weights. "
        "Augmentation varies training inputs. Early stopping limits training once validation "
        "loss stops improving and restores the lowest-loss checkpoint.",
    ),
    "05_architectures": (
        "Plain and residual MLPs",
        "Compare three two-layer plain and residual blocks using Adam at 0.001.",
        "The shortcut adds an identity tensor before each block's output ReLU. It creates "
        "a direct path for gradient flow and adds zero trainable parameters.",
    ),
}


def observed_trends(name, table, history):
    if name == "01_gradient_descent":
        batch, stochastic, mini = list(table.itertuples(index=False))
        return (f"Stochastic SGD ended at {stochastic.final_val_accuracy:.2%} validation "
                f"accuracy after {stochastic.updates:,} updates. Mini-batch reached "
                f"{mini.final_val_accuracy:.2%} after {mini.updates:,} updates, while full-batch "
                f"reached {batch.final_val_accuracy:.2%} after {batch.updates:,} updates.")
    if name == "02_optimizers":
        sgd, momentum, adam, rmsprop = list(table.itertuples(index=False))
        return (f"Relative to SGD, last-epoch validation accuracy changed by "
                f"{(momentum.final_val_accuracy - sgd.final_val_accuracy) * 100:+.2f} percentage "
                f"points with momentum, {(adam.final_val_accuracy - sgd.final_val_accuracy) * 100:+.2f} "
                f"with Adam and {(rmsprop.final_val_accuracy - sgd.final_val_accuracy) * 100:+.2f} "
                "with RMSprop.")
    if name == "03_learning_rates":
        constant, scheduled = list(table.itertuples(index=False))
        difference = scheduled.final_val_loss - constant.final_val_loss
        outcome = ("lower" if difference < 0 else "higher" if difference > 0 else "the same")
        return (f"StepLR ended with {outcome} validation loss "
                f"(scheduled minus constant {difference:+.4f}). Validation accuracy changed "
                f"by {(scheduled.final_val_accuracy - constant.final_val_accuracy) * 100:+.2f} "
                "percentage points relative to constant Adam.")
    if name == "04_regularization":
        baseline = history[history.configuration == "Baseline"]
        best = baseline.loc[baseline.val_loss.idxmin()]
        last = baseline.iloc[-1]
        overfit = last.train_loss < best.train_loss and last.val_loss > best.val_loss
        early = table.loc[table.configuration == "Early stopping"].iloc[0]
        status = "triggered" if early.epochs_run < early.epochs_budget else "used the full budget"
        return (f"Overfitting {'was observed' if overfit else 'was not observed by this criterion'} "
                f"when comparing baseline epoch {int(best.epoch)} with epoch {int(last.epoch)}. "
                f"Training loss moved from {best.train_loss:.4f} to {last.train_loss:.4f} "
                f"and validation loss from {best.val_loss:.4f} to {last.val_loss:.4f}. "
                f"Early stopping {status} after {early.epochs_run} epochs and restored epoch "
                f"{early.best_epoch}. Final accuracy gaps are shown as training minus validation.")
    plain, residual = list(table.itertuples(index=False))
    return (f"Residual minus plain last-epoch validation accuracy was "
            f"{(residual.final_val_accuracy - plain.final_val_accuracy) * 100:+.2f} percentage "
            f"points. The validation-loss difference was "
            f"{residual.final_val_loss - plain.final_val_loss:+.4f}, and both models "
            f"had {plain.parameters:,} trainable parameters.")


def write_report(output):
    lines = ["# Deep Learning Lab observations", "",
             "Accuracies are fractions in the CSVs and percentages below. Model selection uses "
             "minimum validation cross-entropy. Test metrics use the winning restored checkpoint.", ""]
    summary = []
    for name, (title, objective, explanation) in EXPERIMENTS.items():
        lines += [f"## {title}", "", objective, ""]
        failure = output / f"{name}_failure.txt"
        comparison = output / f"{name}_comparison.csv"
        if failure.exists() or not comparison.exists():
            status = "Failed. " + failure.read_text().strip() if failure.exists() else "Pending."
            lines += [status, ""]
            summary.append(f"- **{title}** — {status}")
            continue
        table = pd.read_csv(comparison)
        history = pd.read_csv(output / f"{name}_history.csv")
        test = pd.read_csv(output / f"{name}_test.csv").iloc[0]
        val = table.loc[table.configuration == test.configuration].iloc[0]
        lines += [
            f"Device {val.device}. Training subset {val.train_size:,}, validation subset "
            f"{val.val_size:,}, held-out test subset {test.test_size:,}.", "",
            "| Configuration | Epochs | Updates | Parameters | Seconds | Train loss | Train accuracy | Val loss, first → last | Val accuracy | Accuracy gap | Best val loss (epoch) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in table.itertuples(index=False):
            first = history[history.configuration == row.configuration].iloc[0]
            lines.append(
                f"| {row.configuration} | {row.epochs_run} | {row.updates:,} | {row.parameters:,} | "
                f"{row.runtime_seconds:.2f} | {row.final_train_loss:.4f} | {row.final_train_accuracy:.2%} | "
                f"{first.val_loss:.4f} → {row.final_val_loss:.4f} | {row.final_val_accuracy:.2%} | "
                f"{row.final_accuracy_gap * 100:+.2f} pp | {row.selected_val_loss:.4f} ({row.best_epoch}) |"
            )
        lines += ["", observed_trends(name, table, history), "", explanation, "",
                  f"**Conclusion.** {test.configuration} at epoch {test.best_epoch} had the "
                  f"lowest validation loss ({val.selected_val_loss:.4f}). Its held-out test "
                  f"loss was {test.test_loss:.4f} and accuracy was {test.test_accuracy:.2%}.", ""]
        summary.append(f"- **{title}** — {test.configuration}, validation loss "
                       f"{val.selected_val_loss:.4f}, test accuracy {test.test_accuracy:.2%}, "
                       f"{table.runtime_seconds.sum():.2f} s total training and validation.")
    lines += ["## Summary", "", *summary, "",
              "The regularization experiment uses fewer training images. Each experiment selects "
              "its own checkpoint, so differences across experiments reflect the full training setup.", ""]
    destination = ROOT / "report" if output == ROOT / "results" else output
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "observations.md").write_text("\n".join(lines), encoding="utf-8")
