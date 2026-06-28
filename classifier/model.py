"""Vision Mamba classifier (patch-embed -> bidirectional SSM blocks -> head) and a
small CNN comparator for the RQ6 architecture-defense interaction study."""
import torch
import torch.nn as nn
from .ssm import MambaBlock


class VisionMamba(nn.Module):
    def __init__(self, img_size=32, patch=4, in_ch=3, d_model=96, depth=4,
                 d_state=8, expand=2, num_classes=10, bidirectional=True):
        super().__init__()
        assert img_size % patch == 0
        self.grid = img_size // patch
        n_tokens = self.grid * self.grid
        self.patch_embed = nn.Conv2d(in_ch, d_model, kernel_size=patch, stride=patch)
        self.pos = nn.Parameter(0.02 * torch.randn(1, n_tokens, d_model))
        self.blocks = nn.ModuleList([
            MambaBlock(d_model, d_state, expand, bidirectional=bidirectional) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x):
        x = self.patch_embed(x)                      # (b, d, gh, gw)
        x = x.flatten(2).transpose(1, 2)             # (b, n_tokens, d)
        x = x + self.pos
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x).mean(dim=1)                 # global average pool
        return self.head(x)

    def set_probe(self, target, noise):
        """Inject noise into B / C / delta projections across all SSM blocks (H1)."""
        for blk in self.blocks:
            blk.set_probe(target, noise)


class SmallCNN(nn.Module):
    """Matched-scale conv baseline for the architecture-defense comparison."""
    def __init__(self, in_ch=3, width=48, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1, stride=2), nn.BatchNorm2d(width), nn.ReLU(),
            nn.Conv2d(width, 2 * width, 3, padding=1), nn.BatchNorm2d(2 * width), nn.ReLU(),
            nn.Conv2d(2 * width, 2 * width, 3, padding=1, stride=2), nn.BatchNorm2d(2 * width), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(2 * width, num_classes),
        )

    def forward(self, x):
        return self.net(x)

    def set_probe(self, *a, **k):
        pass


def build_classifier(cfg, num_classes, img_size):
    name = cfg.classifier.name
    if name in ("vision_mamba", "vmamba", "ssm"):
        m = cfg.classifier
        return VisionMamba(img_size=img_size, patch=m.get("patch", 4), d_model=m.get("d_model", 96),
                           depth=m.get("depth", 4), d_state=m.get("d_state", 8),
                           expand=m.get("expand", 2), num_classes=num_classes,
                           bidirectional=m.get("bidirectional", True))
    if name == "cnn":
        return SmallCNN(width=cfg.classifier.get("width", 48), num_classes=num_classes)
    raise ValueError(f"unknown classifier {name}")
