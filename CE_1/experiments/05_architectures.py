from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.experiment import run
from src.utils import arguments

from torch.optim import Adam
from src.models import DeepMLP


def main():
    run(arguments(), "05_architectures", [
        dict(label="Plain", model=DeepMLP, optimizer=lambda p: Adam(p, lr=0.001)),
        dict(label="Residual", model=lambda: DeepMLP(residual=True),
             optimizer=lambda p: Adam(p, lr=0.001)),
    ])


if __name__ == "__main__":
    main()
