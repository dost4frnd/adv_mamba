"""Data loading. Real CIFAR-10 via torchvision; synthetic fallback so the pipeline
runs end-to-end even with no network/dataset (useful for smoke tests and CI)."""
import torch
from torch.utils.data import DataLoader, TensorDataset, Subset

NUM_CLASSES = {"cifar10": 10, "cifar100": 100, "synthetic": 10}
IMG_SIZE = {"cifar10": 32, "cifar100": 32, "synthetic": 32}


def _synthetic(n, num_classes, img_size, seed=0):
    """Deterministic class-correlated images: each class is a colored blob + noise.
    Learnable enough that a tiny model exceeds chance, so the pipeline is meaningful."""
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, num_classes, (n,), generator=g)
    x = 0.1 * torch.rand(n, 3, img_size, img_size, generator=g)
    for i in range(n):
        ch = int(y[i]) % 3
        cx = (int(y[i]) * 7) % img_size
        cy = (int(y[i]) * 5) % img_size
        x[i, ch, max(0, cy - 5):cy + 5, max(0, cx - 5):cx + 5] += 0.8
    return x.clamp(0, 1), y


def get_dataloaders(cfg):
    """Returns (train_loader, test_loader, num_classes). Falls back to synthetic on failure."""
    name = cfg.data.dataset
    bs = cfg.data.batch_size
    img = IMG_SIZE.get(name, 32)
    nc = NUM_CLASSES.get(name, 10)

    if name in ("cifar10", "cifar100"):
        try:
            import torchvision
            import torchvision.transforms as T
            tf = T.Compose([T.ToTensor()])  # keep in [0,1]; attacks/purifier assume this range
            ds_cls = torchvision.datasets.CIFAR10 if name == "cifar10" else torchvision.datasets.CIFAR100
            root = cfg.data.get("root", "./data/_cache")
            train = ds_cls(root, train=True, download=True, transform=tf)
            test = ds_cls(root, train=False, download=True, transform=tf)
            tr = DataLoader(train, batch_size=bs, shuffle=True, num_workers=cfg.data.get("workers", 2), drop_last=True)
            te = DataLoader(test, batch_size=bs, shuffle=False, num_workers=cfg.data.get("workers", 2))
            return tr, te, nc
        except Exception as e:
            print(f"[data] CIFAR unavailable ({e}); using synthetic fallback.")

    n_tr = cfg.data.get("synthetic_train", 512)
    n_te = cfg.data.get("synthetic_test", 256)
    xtr, ytr = _synthetic(n_tr, nc, img, seed=cfg.get("seed", 0))
    xte, yte = _synthetic(n_te, nc, img, seed=cfg.get("seed", 0) + 1)
    tr = DataLoader(TensorDataset(xtr, ytr), batch_size=bs, shuffle=True, drop_last=True)
    te = DataLoader(TensorDataset(xte, yte), batch_size=bs, shuffle=False)
    return tr, te, nc


def eval_subset_loader(test_loader, n, batch_size):
    """A fixed-size deterministic subset of the test set for the expensive robustness eval."""
    ds = test_loader.dataset
    n = min(n, len(ds))
    idx = list(range(n))
    return DataLoader(Subset(ds, idx), batch_size=batch_size, shuffle=False)
