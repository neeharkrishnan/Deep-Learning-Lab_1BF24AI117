"""Fixed Fashion-MNIST partitions and optional training-only augmentation."""
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from src.utils import ROOT, SEED


ORIGINAL_MIRRORS = datasets.FashionMNIST.mirrors


def prepare_data(args, batch_size, reduced=False, augment=False):
    # Torchvision's default Fashion-MNIST mirror uses HTTP.
    datasets.FashionMNIST.mirrors = [
        "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
        *ORIGINAL_MIRRORS,
    ]
    transform = transforms.ToTensor()
    original = datasets.FashionMNIST(ROOT / "data", train=True, download=True,
                                    transform=transform)
    official_test = datasets.FashionMNIST(ROOT / "data", train=False, download=True,
                                         transform=transform)
    train_order = torch.randperm(len(original), generator=torch.Generator().manual_seed(SEED))
    test_order = torch.randperm(len(official_test), generator=torch.Generator().manual_seed(SEED))
    # Reserve validation first so its indices also stay fixed when train size changes.
    train_size = min(args.train_size, args.reg_train_size) if reduced else args.train_size
    validation_ids = train_order[:args.val_size].tolist()
    train_ids = train_order[args.val_size:args.val_size + train_size].tolist()
    training = original
    if augment:
        training = datasets.FashionMNIST(
            ROOT / "data", train=True, transform=transforms.Compose([
                transforms.RandomAffine(degrees=12, translate=(0.10, 0.10),
                                        interpolation=transforms.InterpolationMode.BILINEAR),
                transform,
            ]),
        )
    return (
        DataLoader(Subset(training, train_ids), batch_size=batch_size, shuffle=True,
                   generator=torch.Generator().manual_seed(SEED)),
        DataLoader(Subset(original, train_ids), batch_size=256),
        DataLoader(Subset(original, validation_ids), batch_size=256),
        DataLoader(Subset(official_test, test_order[:args.test_size].tolist()), batch_size=256),
    )
