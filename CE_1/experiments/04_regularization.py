from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.experiment import run
from src.utils import arguments

from torch.optim import Adam
from src.models import MLP


def main():
    args = arguments()
    optimizer = lambda p: Adam(p, lr=0.001)
    model = lambda: MLP(width=512)
    run(args, "04_regularization", [
        dict(label="Baseline", model=model, optimizer=optimizer),
        dict(label="Dropout", model=lambda: MLP(width=512, dropout=0.4), optimizer=optimizer),
        dict(label="L2", model=model, optimizer=lambda p: Adam(p, lr=0.001, weight_decay=0.001)),
        dict(label="Augmentation", model=model, optimizer=optimizer, augment=True),
        dict(label="Early stopping", model=model, optimizer=optimizer, patience=args.patience),
    ], regularization=True)


if __name__ == "__main__":
    main()
