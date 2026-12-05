from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.experiment import run
from src.utils import arguments

from torch.optim import Adam, RMSprop, SGD


def main():
    run(arguments(), "02_optimizers", [
        dict(label="SGD", optimizer=lambda p: SGD(p, lr=0.05)),
        dict(label="Momentum", optimizer=lambda p: SGD(p, lr=0.03, momentum=0.9)),
        dict(label="Adam", optimizer=lambda p: Adam(p, lr=0.001)),
        dict(label="RMSprop", optimizer=lambda p: RMSprop(p, lr=0.0005)),
    ])


if __name__ == "__main__":
    main()
