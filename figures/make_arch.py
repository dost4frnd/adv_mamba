"""Render the architecture figure: the defended inference pipeline (top) and the
adaptive-evaluation view (bottom). This is a STATIC schematic -- it does not depend
on any run, so it is never watermarked. Produces fig_arch.pdf (vector, for the paper)
and fig_arch.png (preview).

Run:  python -m figures.make_arch --out figures
"""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# Muted palette chosen to also read in grayscale.
C_IN     = ("#e9eef5", "#33567a")   # input / data
C_FREQ   = ("#eef3e9", "#5a7d3c")   # optional pre-filter
C_PURIF  = ("#fbfdf7", "#5a7d3c")   # purifier container
C_SUB    = ("#eef3e9", "#5a7d3c")   # purifier sub-modules
C_STRUCT = ("#fff6e6", "#b9892f")   # optional structure conditioning
C_CLS    = ("#ece6f2", "#5b3a73")   # classifier
C_OUT    = ("#e9eef5", "#33567a")   # prediction
C_ATK    = ("#f7e4e4", "#a83232")   # attacker
C_SPAN   = "#a83232"


def _box(ax, cx, cy, w, h, text, colors, dashed=False, fs=9.5, lw=1.5, bold=False):
    fc, ec = colors
    p = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                       boxstyle="round,pad=0.02,rounding_size=0.10",
                       fc=fc, ec=ec, lw=lw, linestyle=("--" if dashed else "-"), zorder=3)
    ax.add_patch(p)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, zorder=4,
            color="black", weight=("bold" if bold else "normal"))


def _arrow(ax, x1, y1, x2, y2, color="#333333", lw=1.7, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                 mutation_scale=15, lw=lw, color=color, linestyle=ls,
                 zorder=2, shrinkA=1, shrinkB=1))


def make_arch(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11.0, 4.6))
    ax.set_xlim(0, 17.4)
    ax.set_ylim(0, 8.2)
    ax.axis("off")

    yc = 5.6           # main-flow centre line
    hh = 1.35          # main box height

    # ----- faint span behind purifier+classifier: "this whole composite is differentiated" -----
    span = FancyBboxPatch((2.75, 3.55), 11.95, 3.7,
                          boxstyle="round,pad=0.02,rounding_size=0.12",
                          fc="none", ec=C_SPAN, lw=1.1, linestyle=(0, (4, 3)), zorder=1)
    ax.add_patch(span)
    ax.text(8.7, 7.5, r"composite $f_\theta\!\circ g_\phi$ (differentiated end-to-end by the attacker)",
            ha="center", va="center", fontsize=8.5, color=C_SPAN, style="italic", zorder=4)

    # ----- main pipeline boxes -----
    _box(ax, 1.4, yc, 1.9, hh, "Input\n" + r"$x$ (clean or $x{+}\delta$)", C_IN, fs=9.5)
    _box(ax, 3.95, yc, 2.0, hh, "Frequency-aware\npre-filter\n(attenuate HF)", C_FREQ,
         dashed=True, fs=8.6)

    # purifier container
    _box(ax, 7.45, yc, 3.7, 2.9, "", C_PURIF, lw=1.7)
    ax.text(7.45, yc + 1.05, r"Accelerated purifier $g_\phi$", ha="center", va="center",
            fontsize=9.5, weight="bold", zorder=4)
    _box(ax, 6.6, yc - 0.15, 1.35, 1.0, "forward\nnoise " + r"$\to t^\star$", C_SUB, fs=8.2)
    _box(ax, 8.45, yc - 0.15, 1.55, 1.0, "few-step\nreverse\n(consistency)", C_SUB, fs=8.0)
    _arrow(ax, 6.6 + 0.68, yc - 0.15, 8.45 - 0.78, yc - 0.15)

    # optional structure/edge conditioning feeding the reverse denoiser from below
    _box(ax, 8.45, 2.9, 2.0, 1.0, "structure / edge\nconditioning", C_STRUCT,
         dashed=True, fs=8.2)
    _arrow(ax, 8.45, 2.9 + 0.5, 8.45, yc - 0.15 - 0.5, color=C_STRUCT[1], ls="--", lw=1.4)

    _box(ax, 10.85, yc, 1.55, hh, "purified\n" + r"$\hat{x}$", C_OUT, fs=9.5)
    _box(ax, 13.3, yc, 2.55, hh,
         r"Vision Mamba $f_\theta$" + "\npatch-embed ·\nbi-scan blocks · head", C_CLS, fs=8.4)
    _box(ax, 16.15, yc, 1.5, hh, "predict\n" + r"$\hat{y}$", C_OUT, fs=9.5)

    # ----- main-flow arrows -----
    _arrow(ax, 1.4 + 0.95, yc, 3.95 - 1.0, yc)
    _arrow(ax, 3.95 + 1.0, yc, 7.45 - 1.85, yc)
    _arrow(ax, 7.45 + 1.85, yc, 10.85 - 0.78, yc)
    _arrow(ax, 10.85 + 0.78, yc, 13.3 - 1.28, yc)
    _arrow(ax, 13.3 + 1.28, yc, 16.15 - 0.75, yc)

    # "optional" hint
    ax.text(3.95, yc - 1.05, "optional (C4)", ha="center", va="center",
            fontsize=7.2, color=C_FREQ[1], style="italic")
    ax.text(8.45, 2.1, "optional (C3)", ha="center", va="center",
            fontsize=7.2, color=C_STRUCT[1], style="italic")

    # ----- adaptive attacker (bottom) -----
    _box(ax, 9.9, 0.88, 9.55, 1.5,
         "Adaptive attacker: optimise " + r"$\delta$" + " against the full composite\n"
         + r"PGD+EOT (direct gradients)   $\bullet$   $N$-evaluation   $\bullet$   "
         + "Square / transfer cross-checks", C_ATK, fs=8.3, lw=1.5)
    # arrow from attacker back up to the input (the delta injection)
    ax.add_patch(FancyArrowPatch((5.2, 1.05), (1.4, yc - hh / 2),
                 connectionstyle="arc3,rad=-0.22", arrowstyle="-|>",
                 mutation_scale=15, lw=1.7, color=C_SPAN, linestyle="--", zorder=2))
    ax.text(2.4, 2.85, r"inject $\delta$", ha="center", va="center",
            fontsize=8.0, color=C_SPAN, style="italic")

    fig.tight_layout(pad=0.4)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"fig_arch.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[arch] wrote fig_arch.pdf and fig_arch.png to {out_dir}/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    make_arch(a.out)


if __name__ == "__main__":
    main()
