from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.experiment import run
from src.utils import arguments

from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR


def main():
    args = arguments()
    optimizer = lambda p: Adam(p, lr=0.001)
    run(args, "03_learning_rates", [
        dict(label="Constant", optimizer=optimizer),
        dict(label="StepLR", optimizer=optimizer,
             scheduler=lambda opt: StepLR(opt, step_size=max(1, args.epochs // 2), gamma=0.3)),
    ])


if __name__ == "__main__":
    main()
