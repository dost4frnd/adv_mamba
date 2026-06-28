"""Shared utilities: config loading, seeding, device selection, timing, IO."""
import os, json, time, random, argparse
import numpy as np
import torch
import yaml


class Config(dict):
    """Dict with attribute access and recursive wrapping. Lets us write cfg.train.epochs."""
    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return Config(v) if isinstance(v, dict) else v

    def __setattr__(self, k, v):
        self[k] = v


def load_config(path, overrides=None):
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    cfg = Config(cfg)
    # apply dotted overrides like train.epochs=2
    for ov in (overrides or []):
        if "=" not in ov:
            continue
        key, val = ov.split("=", 1)
        try:
            val = yaml.safe_load(val)  # parse ints/floats/bools/lists
        except Exception:
            pass
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = val
    return cfg


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(prefer="cuda"):
    if prefer == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class Timer:
    """Context manager returning elapsed seconds in .dt (CUDA-synced if applicable)."""
    def __init__(self, device=None):
        self.device = device
        self.dt = 0.0

    def __enter__(self):
        if self.device is not None and self.device.type == "cuda":
            torch.cuda.synchronize()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        if self.device is not None and self.device.type == "cuda":
            torch.cuda.synchronize()
        self.dt = time.perf_counter() - self.t0


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def save_json(obj, path):
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def base_arg_parser(description=""):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", required=True, help="path to YAML config")
    p.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. train.epochs=2")
    return p
