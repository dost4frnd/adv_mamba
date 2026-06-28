"""Gaussian diffusion with two purification paths:
  * standard  : forward-noise to t* then multi-step DDIM reverse  (DiffPure-style)  -> C1
  * accelerated: single-step x0 prediction (1 NFE, consistency-style)               -> C2 / few-step

Model operates in [-1,1]; callers pass images in [0,1] and get [0,1] back.
purify() is differentiable by default so adaptive EOT-PGD can backprop the full pipeline.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _to_model(x):   # [0,1] -> [-1,1]
    return x * 2 - 1


def _from_model(x):  # [-1,1] -> [0,1]
    return ((x + 1) / 2).clamp(0, 1)


class GaussianDiffusion(nn.Module):
    def __init__(self, model, timesteps=200, beta_start=1e-4, beta_end=2e-2):
        super().__init__()
        self.model = model
        self.T = timesteps
        betas = torch.linspace(beta_start, beta_end, timesteps)
        alphas = 1.0 - betas
        acp = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("acp", acp)

    def q_sample(self, x0, t, noise):
        a = self.acp[t].view(-1, 1, 1, 1)
        return a.sqrt() * x0 + (1 - a).sqrt() * noise

    def predict_x0(self, xt, t, eps):
        a = self.acp[t].view(-1, 1, 1, 1)
        return (xt - (1 - a).sqrt() * eps) / a.sqrt().clamp(min=1e-8)

    # ---- training ----
    def p_losses(self, x0_01):
        x0 = _to_model(x0_01)
        b = x0.size(0)
        t = torch.randint(0, self.T, (b,), device=x0.device)
        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)
        eps = self.model(xt, t)
        return F.mse_loss(eps, noise)

    # ---- accelerated: single-step denoise to x0 (1 NFE) ----
    def purify_single_step(self, x_01, t_star):
        x0 = _to_model(x_01)
        b = x0.size(0)
        t = torch.full((b,), t_star, device=x0.device, dtype=torch.long)
        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)
        eps = self.model(xt, t)
        x0_hat = self.predict_x0(xt, t, eps)
        return _from_model(x0_hat)

    # ---- standard: forward to t_star, multi-step DDIM reverse (eta=0) ----
    def purify_ddim(self, x_01, t_star, steps=10):
        x0 = _to_model(x_01)
        b = x0.size(0)
        t0 = torch.full((b,), t_star, device=x0.device, dtype=torch.long)
        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t0, noise)

        seq = torch.linspace(t_star, 0, steps + 1, device=x0.device).round().long().tolist()
        for i in range(len(seq) - 1):
            t_cur, t_nxt = seq[i], seq[i + 1]
            tt = torch.full((b,), t_cur, device=x0.device, dtype=torch.long)
            eps = self.model(xt, tt)
            x0_hat = self.predict_x0(xt, tt, eps)
            a_nxt = self.acp[t_nxt].view(-1, 1, 1, 1)
            xt = a_nxt.sqrt() * x0_hat + (1 - a_nxt).sqrt() * eps
        return _from_model(xt)
