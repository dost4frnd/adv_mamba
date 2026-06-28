"""Sensitivity analysis (H1): does perturbing the SSM's B/C projections degrade
accuracy more than perturbing Delta? Injects matched-magnitude noise into each
target in turn and reports the accuracy drop."""
import torch


@torch.no_grad()
def bc_delta_sensitivity(model, loader, device, noise_levels=(0.05, 0.1, 0.2), targets=("B", "C", "delta")):
    if not hasattr(model, "set_probe"):
        return {}
    model.eval()

    def acc():
        c, n = 0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            c += (model(x).argmax(1) == y).sum().item(); n += x.size(0)
        return c / max(n, 1)

    model.set_probe(None, 0.0)
    base = acc()
    out = {"baseline": base, "drops": {}}
    for tgt in targets:
        out["drops"][tgt] = {}
        for nl in noise_levels:
            model.set_probe(tgt, nl)
            out["drops"][tgt][nl] = base - acc()      # positive = accuracy lost
        model.set_probe(None, 0.0)
    return out
