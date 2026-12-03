from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.experiment import run
from src.utils import arguments

from torch.optim import SGD


def main():
    args = arguments()
    run(args, "01_gradient_descent", [
        dict(label=label, batch_size=size, optimizer=lambda p: SGD(p, lr=0.01))
        for label, size in (("Batch", args.train_size), ("Stochastic", 1),
                            ("Mini-batch", args.batch_size))
    ])


if __name__ == "__main__":
    main()
