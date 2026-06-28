"""Adaptive attacks against the stochastic purification defense.

Following the evaluation methodology the field now recommends (Lee & Kim 2023):
  * EOT-PGD with DIRECT gradients through the purifier+classifier is the primary
    adaptive attack (BPDA-only under-estimates the attacker for diffusion purification).
  * BPDA is included as a weaker reference point so reviewers see the spread.

`defended` is a DefendedModel; calling it re-samples the purifier's randomness, which
is exactly what EOT averages over.
"""
import torch
import torch.nn.functional as F


def eot_pgd(defended, x, y, eps, alpha=None, steps=10, eot_samples=4, random_start=True):
    """PGD where each step's gradient is averaged over `eot_samples` purifier draws
    (Expectation Over Transformation), using direct gradients through the pipeline."""
    alpha = alpha or 2.5 * eps / steps
    x_orig = x.clone().detach()
    x_adv = x_orig.clone()
    if random_start:
        x_adv = (x_adv + torch.empty_like(x_adv).uniform_(-eps, eps)).clamp(0, 1)
    for _ in range(steps):
        x_adv = x_adv.detach().requires_grad_(True)
        grad = torch.zeros_like(x_adv)
        for _ in range(eot_samples):
            logits = defended(x_adv, differentiable=True)   # re-samples purifier noise
            loss = F.cross_entropy(logits, y)
            g, = torch.autograd.grad(loss, x_adv, retain_graph=False)
            grad = grad + g
        grad = grad / eot_samples
        x_adv = x_adv.detach() + alpha * grad.sign()
        x_adv = torch.min(torch.max(x_adv, x_orig - eps), x_orig + eps).clamp(0, 1)
    return x_adv.detach()


def bpda_pgd(defended, x, y, eps, alpha=None, steps=10, eot_samples=2, random_start=True):
    """Backward-Pass Differentiable Approximation: forward through the real purifier,
    but treat it as identity on the backward pass (gradient taken at the purified point).
    Reported as a weaker reference vs eot_pgd."""
    alpha = alpha or 2.5 * eps / steps
    x_orig = x.clone().detach()
    x_adv = x_orig.clone()
    if random_start:
        x_adv = (x_adv + torch.empty_like(x_adv).uniform_(-eps, eps)).clamp(0, 1)
    clf = defended.classifier
    pur = defended.purifier
    for _ in range(steps):
        grad = torch.zeros_like(x_adv)
        for _ in range(eot_samples):
            x_pur = pur.purify(x_adv.detach(), differentiable=False).detach().requires_grad_(True)
            loss = F.cross_entropy(clf(x_pur), y)
            g, = torch.autograd.grad(loss, x_pur)
            grad = grad + g                                  # identity backward: d(pur)/dx ~= I
        grad = grad / eot_samples
        x_adv = x_adv.detach() + alpha * grad.sign()
        x_adv = torch.min(torch.max(x_adv, x_orig - eps), x_orig + eps).clamp(0, 1)
    return x_adv.detach()
