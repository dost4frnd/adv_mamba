"""Profiling helpers: param count, per-image latency, optional FLOPs."""
import torch
from .config import Timer


def count_params(model):
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def measure_latency(fn, sample, device, warmup=2, iters=10):
    """Average wall-clock seconds per call of fn(sample). Returns (mean_s, per_image_ms)."""
    for _ in range(warmup):
        fn(sample)
    times = []
    for _ in range(iters):
        with Timer(device) as t:
            fn(sample)
        times.append(t.dt)
    mean_s = sum(times) / len(times)
    bsz = sample.shape[0] if hasattr(sample, "shape") else 1
    return mean_s, 1000.0 * mean_s / max(bsz, 1)


def try_flops(model, sample):
    """Best-effort FLOPs via thop if installed; else None."""
    try:
        from thop import profile
        macs, _ = profile(model, inputs=(sample,), verbose=False)
        return float(macs) * 2.0  # MACs -> FLOPs
    except Exception:
        return None
