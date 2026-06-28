"""Generate publication-style figures from pipeline outputs.

  fig_samples.png    : clean / adversarial / purified panel
  fig_robustness.png : robust accuracy per attack across configs C0-C4
  fig_tradeoff.png   : latency vs robustness (the deployment Pareto view)
  fig_sensitivity.png: B/C/Delta sensitivity (H1)

Run:  python -m figures.make_figures --results results --out figures
"""
import os, sys, json, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def load_results(results_dir):
    with open(os.path.join(results_dir, "results.json")) as f:
        return json.load(f)


def _is_paper_scale(results_dir):
    try:
        with open(os.path.join(results_dir, "results.json")) as f:
            return bool(json.load(f).get("provenance", {}).get("paper_scale", False))
    except Exception:
        return False


def _stamp(fig, results_dir):
    """Overlay a SMOKE watermark unless the run is paper-scale, so a figure lifted
    straight into a paper still announces that it is not a real result."""
    if _is_paper_scale(results_dir):
        return
    fig.text(0.5, 0.5, "SMOKE - NOT VALID RESULTS", fontsize=26, color="red",
             alpha=0.30, ha="center", va="center", rotation=30, weight="bold",
             transform=fig.transFigure, zorder=1000)


def fig_samples(results_dir, out_dir):
    p = os.path.join(results_dir, "samples.pt")
    if not os.path.exists(p):
        return
    s = torch.load(p)
    keys = [k for k in ["clean", "adv", "purified"] if k in s]
    if not keys:
        return
    n = min(6, s[keys[0]].shape[0])
    fig, ax = plt.subplots(len(keys), n, figsize=(1.4 * n, 1.5 * len(keys)))
    ax = np.atleast_2d(ax)
    for r, k in enumerate(keys):
        for c in range(n):
            img = s[k][c].permute(1, 2, 0).clamp(0, 1).numpy()
            ax[r, c].imshow(img); ax[r, c].axis("off")
            if c == 0:
                ax[r, c].set_ylabel(k, rotation=0, ha="right", va="center", fontsize=11)
    fig.suptitle("Clean vs Adversarial vs Purified (proposed method)", fontsize=11)
    fig.tight_layout()
    _stamp(fig, results_dir)
    fig.savefig(os.path.join(out_dir, "fig_samples.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_robustness(results_dir, out_dir):
    data = load_results(results_dir); rows = data["rows"]
    attack_keys = ["FGSM", "PGD", "EOT_PGD", "BPDA_PGD", "Square_bb", "Transfer"]
    present = [a for a in attack_keys if any(a in r for r in rows)]
    configs = [r["config"] for r in rows]
    x = np.arange(len(configs)); w = 0.8 / max(len(present), 1)
    fig, ax = plt.subplots(figsize=(max(7, 1.3 * len(configs)), 4))
    for i, a in enumerate(present):
        vals = [r.get(a, np.nan) if isinstance(r.get(a, np.nan), (int, float)) else np.nan for r in rows]
        ax.bar(x + i * w, vals, w, label=a)
    ax.set_xticks(x + w * (len(present) - 1) / 2)
    ax.set_xticklabels(configs, rotation=20, ha="right")
    ax.set_ylabel("robust accuracy"); ax.set_ylim(0, 1)
    ax.set_title("Robust accuracy by attack across configurations")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    _stamp(fig, results_dir)
    fig.savefig(os.path.join(out_dir, "fig_robustness.png"), dpi=150)
    plt.close(fig)


def fig_tradeoff(results_dir, out_dir):
    data = load_results(results_dir); rows = data["rows"]

    def robustness(r):
        for k in ["EOT_PGD", "BPDA_PGD", "PGD"]:
            if isinstance(r.get(k), (int, float)):
                return r[k]
        return np.nan
    lat = [r.get("latency_ms_per_img", np.nan) for r in rows]
    rob = [robustness(r) for r in rows]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(lat, rob, s=60)
    for r, lx, ry in zip(rows, lat, rob):
        ax.annotate(r["config"], (lx, ry), fontsize=8,
                    xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("latency (ms / image)"); ax.set_ylabel("robust accuracy (strongest attack)")
    ax.set_title("Latency vs robustness trade-off")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _stamp(fig, results_dir)
    fig.savefig(os.path.join(out_dir, "fig_tradeoff.png"), dpi=150)
    plt.close(fig)


def fig_sensitivity(results_dir, out_dir):
    data = load_results(results_dir); sens = data.get("sensitivity") or {}
    if not sens or "drops" not in sens:
        return
    targets = list(sens["drops"].keys())
    levels = sorted({float(l) for t in targets for l in sens["drops"][t]})
    fig, ax = plt.subplots(figsize=(6, 4))
    for t in targets:
        ys = [sens["drops"][t].get(l, sens["drops"][t].get(str(l), np.nan)) for l in levels]
        ax.plot(levels, ys, marker="o", label=t)
    ax.set_xlabel("injected noise level"); ax.set_ylabel("accuracy drop")
    ax.set_title("SSM parameter sensitivity (H1): B / C vs Delta")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    _stamp(fig, results_dir)
    fig.savefig(os.path.join(out_dir, "fig_sensitivity.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    # Static schematic (run-independent, never watermarked).
    try:
        from figures.make_arch import make_arch
        make_arch(a.out)
    except Exception as e:
        print(f"[figures] arch diagram skipped: {e}")
    fig_samples(a.results, a.out)
    fig_robustness(a.results, a.out)
    fig_tradeoff(a.results, a.out)
    fig_sensitivity(a.results, a.out)
    print(f"[figures] written to {a.out}/")


if __name__ == "__main__":
    main()
