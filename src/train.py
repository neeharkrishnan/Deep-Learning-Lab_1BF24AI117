"""Training, validation-based selection and per-epoch measurements."""
from copy import deepcopy
from time import perf_counter

import torch
from torch import nn


def evaluate(model, loader, device):
    model.eval()
    totals = torch.zeros(2, device=device)
    count = 0
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            totals[0] += nn.functional.cross_entropy(logits, labels, reduction="sum")
            totals[1] += (logits.argmax(1) == labels).sum()
            count += labels.numel()
    loss, correct = totals.cpu().tolist()
    return loss / count, correct / count


def fit(model, optimizer, loaders, device, epochs, scheduler=None, patience=None):
    training, clean_training, validation, _ = loaders
    criterion = nn.CrossEntropyLoss()
    history = []
    best_loss = float("inf")
    updates = 0
    start = perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        lr = optimizer.param_groups[0]["lr"]
        for images, labels in training:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            updates += 1
        train_loss, train_accuracy = evaluate(model, clean_training, device)
        val_loss, val_accuracy = evaluate(model, validation, device)
        history.append(dict(epoch=epoch, learning_rate=lr, updates=updates,
                            train_loss=train_loss, train_accuracy=train_accuracy,
                            val_loss=val_loss, val_accuracy=val_accuracy,
                            accuracy_gap=train_accuracy - val_accuracy,
                            loss_gap=val_loss - train_loss))
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
        if scheduler is not None:
            scheduler.step()
        if patience is not None and epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    return history, best_epoch, perf_counter() - start
