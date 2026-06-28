"""Gradient-free / transfer attacks. These cross-check the gradient-based numbers:
a defense that looks robust only because gradients are masked will still fall to a
black-box or transfer attack, so agreement across them is evidence the robustness is real."""
import torch
import torch.nn.functional as F


@torch.no_grad()
def _margin_loss(logits, y):
    # higher = more adversarial; correct-class logit minus best other
    onehot = F.one_hot(y, logits.shape[1]).bool()
    correct = logits[onehot]
    other = logits.masked_fill(onehot, -1e9).max(1).values
    return correct - other          # want to minimize -> push below 0


@torch.no_grad()
def square_attack_linf(model, x, y, eps, n_queries=200, p_init=0.3):
    """Simplified score-based Square Attack (L-inf). Random square updates kept when
    they reduce the margin. Deterministic-free: no gradients used at all."""
    b, c, h, w = x.shape
    x_best = x.clone()
    # init with vertical stripes at +-eps (standard Square init)
    init = eps * (2 * (torch.rand(b, c, 1, w, device=x.device) > 0.5).float() - 1)
    x_best = (x + init).clamp(0, 1)
    loss_best = _margin_loss(model(x_best), y)

    for q in range(n_queries):
        p = p_init * max(0.0, 1 - q / n_queries)
        s = max(1, int(round((p * h * w) ** 0.5)))
        s = min(s, h, w)
        cy = torch.randint(0, h - s + 1, (1,)).item()
        cx = torch.randint(0, w - s + 1, (1,)).item()
        x_new = x_best.clone()
        patch = eps * (2 * (torch.rand(b, c, 1, 1, device=x.device) > 0.5).float() - 1)
        region = x[:, :, cy:cy + s, cx:cx + s] + patch
        x_new[:, :, cy:cy + s, cx:cx + s] = region.clamp(
            x[:, :, cy:cy + s, cx:cx + s] - eps, x[:, :, cy:cy + s, cx:cx + s] + eps).clamp(0, 1)
        loss_new = _margin_loss(model(x_new), y)
        improve = loss_new < loss_best                      # lower margin = better attack
        x_best = torch.where(improve.view(-1, 1, 1, 1), x_new, x_best)
        loss_best = torch.where(improve, loss_new, loss_best)
    return x_best


def transfer_attack(surrogate, x, y, eps, steps=10):
    """Craft PGD adversarials on a surrogate model; the pipeline evaluates them on the
    defended target. Tests whether 'robustness' is just non-transferable gradient masking."""
    from .gradient import pgd_linf
    return pgd_linf(surrogate, x, y, eps, steps=steps)
