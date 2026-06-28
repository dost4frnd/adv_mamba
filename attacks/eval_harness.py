"""Attack registry + N-evaluation for stochastic defenses.

N-evaluation (DiffHammer 2024): a stochastic defense may pass once and fail on
resubmission, so we report (a) mean robust accuracy across N independent purifier draws
and (b) the stricter 'all-N-correct' accuracy, which counts a sample robust only if it
survives every draw -- the resubmit-aware number."""
import torch

from .gradient import fgsm, pgd_linf
from .adaptive import eot_pgd, bpda_pgd
from .blackbox import square_attack_linf, transfer_attack


def n_evaluation(defended, x_adv, y, n_draws=5):
    """Returns dict with mean accuracy over draws and all-draws-correct accuracy."""
    defended.eval()
    correct_counts = torch.zeros_like(y, dtype=torch.long)
    accs = []
    with torch.no_grad():
        for _ in range(n_draws):
            pred = defended(x_adv, differentiable=False).argmax(1)
            ok = (pred == y)
            accs.append(ok.float().mean().item())
            correct_counts += ok.long()
    return {
        "robust_acc_mean": sum(accs) / len(accs),
        "robust_acc_all_n": (correct_counts == n_draws).float().mean().item(),
        "n_draws": n_draws,
    }
