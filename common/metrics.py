"""Evaluation metrics. PSNR/SSIM implemented locally (no extra deps); LPIPS optional."""
import math
import torch
import torch.nn.functional as F


@torch.no_grad()
def accuracy(logits, targets):
    pred = logits.argmax(1)
    return (pred == targets).float().mean().item()


@torch.no_grad()
def attack_success_rate(logits_adv, targets, originally_correct_mask=None):
    """Fraction of (originally-correct) samples that are now misclassified."""
    wrong = logits_adv.argmax(1) != targets
    if originally_correct_mask is not None:
        if originally_correct_mask.sum() == 0:
            return 0.0
        return (wrong & originally_correct_mask).float().sum().item() / originally_correct_mask.sum().item()
    return wrong.float().mean().item()


@torch.no_grad()
def psnr(x, y, max_val=1.0):
    mse = F.mse_loss(x, y).item()
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10((max_val ** 2) / mse)


def _gaussian_window(window_size, sigma, channels, device):
    coords = torch.arange(window_size, device=device).float() - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).unsqueeze(0)
    win2d = (g.t() @ g).unsqueeze(0).unsqueeze(0)
    return win2d.expand(channels, 1, window_size, window_size).contiguous()


@torch.no_grad()
def ssim(x, y, window_size=11, sigma=1.5, max_val=1.0):
    """Mean SSIM over a batch. x,y in [0,1], shape (B,C,H,W)."""
    c = x.shape[1]
    win = _gaussian_window(window_size, sigma, c, x.device)
    pad = window_size // 2
    mu_x = F.conv2d(x, win, padding=pad, groups=c)
    mu_y = F.conv2d(y, win, padding=pad, groups=c)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sx = F.conv2d(x * x, win, padding=pad, groups=c) - mu_x2
    sy = F.conv2d(y * y, win, padding=pad, groups=c) - mu_y2
    sxy = F.conv2d(x * y, win, padding=pad, groups=c) - mu_xy
    c1, c2 = (0.01 * max_val) ** 2, (0.03 * max_val) ** 2
    s = ((2 * mu_xy + c1) * (2 * sxy + c2)) / ((mu_x2 + mu_y2 + c1) * (sx + sy + c2))
    return s.mean().item()


class LPIPSWrapper:
    """Optional LPIPS. Returns None if the `lpips` package / weights are unavailable."""
    def __init__(self, device):
        self.fn = None
        try:
            import lpips  # noqa
            self.fn = lpips.LPIPS(net="alex").to(device).eval()
        except Exception:
            self.fn = None

    @torch.no_grad()
    def __call__(self, x, y):
        if self.fn is None:
            return None
        return self.fn(2 * x - 1, 2 * y - 1).mean().item()  # lpips expects [-1,1]
