"""White-box gradient attacks (L-inf): FGSM and PGD. `model` is any callable x -> logits."""
import torch
import torch.nn.functional as F


def fgsm(model, x, y, eps):
    x = x.clone().detach().requires_grad_(True)
    loss = F.cross_entropy(model(x), y)
    grad, = torch.autograd.grad(loss, x)
    x_adv = (x + eps * grad.sign()).clamp(0, 1)
    return x_adv.detach()


def pgd_linf(model, x, y, eps, alpha=None, steps=10, random_start=True):
    alpha = alpha or 2.5 * eps / steps
    x_orig = x.clone().detach()
    x_adv = x_orig.clone()
    if random_start:
        x_adv = x_adv + torch.empty_like(x_adv).uniform_(-eps, eps)
        x_adv = x_adv.clamp(0, 1)
    for _ in range(steps):
        x_adv = x_adv.detach().requires_grad_(True)
        loss = F.cross_entropy(model(x_adv), y)
        grad, = torch.autograd.grad(loss, x_adv)
        x_adv = x_adv.detach() + alpha * grad.sign()
        x_adv = torch.min(torch.max(x_adv, x_orig - eps), x_orig + eps).clamp(0, 1)
    return x_adv.detach()
