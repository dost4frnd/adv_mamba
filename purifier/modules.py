"""Structural-preservation and frequency-aware modules (the C3 / C4 add-ons).

Caveat carried from the research design: both modules draw structure/frequency
content from a possibly-adversarial input, so they are explicitly included in the
adaptive evaluation to check they do not open a new attack surface (H4/H5)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _gauss_kernel(channels, k=5, sigma=1.0, device="cpu"):
    ax = torch.arange(k, device=device).float() - k // 2
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2)); g = g / g.sum()
    ker = torch.outer(g, g)[None, None]
    return ker.expand(channels, 1, k, k).contiguous()


def gaussian_blur(x, k=5, sigma=1.0):
    c = x.shape[1]
    ker = _gauss_kernel(c, k, sigma, x.device).to(x.dtype)
    return F.conv2d(x, ker, padding=k // 2, groups=c)


def structure_preserve(purified, original, strength=0.5):
    """Keep low frequencies from the purified image; re-inject a controlled fraction
    of the original's high-frequency detail to counter over-smoothing.
    strength=0 -> pure purified; strength=1 -> original detail fully re-added."""
    low = gaussian_blur(purified)
    detail_pur = purified - low
    detail_org = original - gaussian_blur(original)
    out = low + (1 - strength) * detail_pur + strength * detail_org
    return out.clamp(0, 1)


def frequency_filter(x, cutoff_ratio=0.5, attenuation=0.3):
    """Attenuate high-frequency content (where L-inf adversarial energy concentrates).
    cutoff_ratio: fraction of the spectrum radius kept unattenuated.
    attenuation:  multiplier applied to frequencies beyond the cutoff (0..1)."""
    b, c, h, w = x.shape
    fx = torch.fft.fftshift(torch.fft.fft2(x, norm="ortho"), dim=(-2, -1))
    yy = torch.linspace(-1, 1, h, device=x.device).view(h, 1)
    xx = torch.linspace(-1, 1, w, device=x.device).view(1, w)
    radius = torch.sqrt(yy ** 2 + xx ** 2)
    mask = torch.where(radius <= cutoff_ratio, torch.ones_like(radius),
                       torch.full_like(radius, attenuation))
    fx = fx * mask[None, None]
    out = torch.fft.ifft2(torch.fft.ifftshift(fx, dim=(-2, -1)), norm="ortho").real
    return out.clamp(0, 1)
