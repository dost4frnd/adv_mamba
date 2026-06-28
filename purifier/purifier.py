"""Purifier wrapper mapping the five compared configurations to a single .purify() API:

  none        -> C0 (identity; undefended)
  standard    -> C1 (multi-step DDIM purification)
  accelerated -> C2 (single-step / few-step purification)
  structural  -> C3 (accelerated + structure preservation)
  full        -> C4 (frequency pre-filter + accelerated + structure preservation)

`differentiable=True` keeps the graph so adaptive EOT-PGD can attack the whole pipeline.
"""
import torch
import torch.nn as nn
from .modules import structure_preserve, frequency_filter


class Purifier(nn.Module):
    def __init__(self, diffusion, mode="accelerated", t_star=40, ddim_steps=10,
                 struct_strength=0.5, freq_cutoff=0.5, freq_atten=0.3, accel_steps=1):
        super().__init__()
        self.diffusion = diffusion
        self.mode = mode
        self.t_star = t_star
        self.ddim_steps = ddim_steps
        self.accel_steps = accel_steps
        self.struct_strength = struct_strength
        self.freq_cutoff = freq_cutoff
        self.freq_atten = freq_atten

    def _accelerated(self, x):
        if self.accel_steps <= 1:
            return self.diffusion.purify_single_step(x, self.t_star)
        return self.diffusion.purify_ddim(x, self.t_star, steps=self.accel_steps)

    def _core(self, x):
        if self.mode == "none":
            return x
        if self.mode == "standard":
            return self.diffusion.purify_ddim(x, self.t_star, steps=self.ddim_steps)
        if self.mode == "accelerated":
            return self._accelerated(x)
        if self.mode == "structural":
            return structure_preserve(self._accelerated(x), x, self.struct_strength)
        if self.mode == "full":
            xf = frequency_filter(x, self.freq_cutoff, self.freq_atten)
            return structure_preserve(self._accelerated(xf), x, self.struct_strength)
        raise ValueError(f"unknown purifier mode {self.mode}")

    def purify(self, x, differentiable=True):
        if differentiable:
            return self._core(x)
        with torch.no_grad():
            return self._core(x)

    def forward(self, x):
        return self.purify(x, differentiable=True)


class DefendedModel(nn.Module):
    """purifier -> classifier, as one stochastic module (what the attacker targets)."""
    def __init__(self, purifier, classifier):
        super().__init__()
        self.purifier = purifier
        self.classifier = classifier

    def forward(self, x, differentiable=True):
        return self.classifier(self.purifier.purify(x, differentiable=differentiable))
