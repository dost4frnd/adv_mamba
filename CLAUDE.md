# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A reproducible research package for a paper: **accelerated diffusion/consistency
purification as an adversarial defense for Vision Mamba (SSM) image classifiers**,
evaluated under best-practice adaptive attacks. The whole repo is engineered so that
*one command trains, evaluates, makes figures/tables, and compiles the IEEE PDF*.
Read `RESEARCH_DESIGN.md` for the scientific framing (hypotheses, RQs); it is the
source of truth for *why* each piece exists.

## Commands

```bash
bash scripts/setup.sh      # install deps (installs CPU torch; use the CUDA build on a GPU box)
bash scripts/run_smoke.sh  # full pipeline on CPU + synthetic data, minutes — verify the toolchain
bash scripts/run_all.sh    # real CIFAR-10 run, sized for a small (~2 GB) GPU, then build the PDF
bash scripts/run_big.sh    # full-scale run for a large GPU (main_big branch; full 10k + full attacks)
bash scripts/make_paper.sh # figures -> LaTeX tables -> compile paper/main.pdf from current results/
```

Run the pipeline directly (this is the single entry point for all experiments):

```bash
python -m experiments.run_pipeline --config configs/smoke.yaml
python -m experiments.run_pipeline --config configs/cifar10_2gb.yaml --set eval.subset=1000 classifier.epochs=30
```

- `--set` applies dotted YAML overrides (e.g. `eval.subset=1000`, `purifier.epochs=10`),
  parsed as YAML so ints/floats/bools/lists work. This is how you tweak a run without
  editing the config.
- There is **no test suite, linter, or build system**. The smoke run *is* the integration
  test — if `scripts/run_smoke.sh` produces `results/`, `figures/*.png`, and
  `paper/main.pdf`, the toolchain is healthy. To test a single stage, run that module
  directly (e.g. `python -m figures.make_figures --results results --out figures`).
- The PDF step needs a LaTeX toolchain with IEEEtran (`latexmk` preferred; falls back to
  `pdflatex`+`bibtex`). Everything except the final PDF works without LaTeX.

## Running on this machine (git, env, and hard-won gotchas)

This repo is on GitHub at `git@github.com:dost4frnd/adv_mamba.git` with two branches:
- **`main`** — frozen snapshot of a *tractable, undertrained* PAPER-SCALE CANDIDATE run
  (real CIFAR-10, `eval.subset=1000`) produced on a 2 GB laptop GPU; see `RUN_SUMMARY.pdf`.
- **`main_big`** — the active dev branch; adds the full-scale big-GPU path. **Land code/doc
  changes here, keep `main` frozen** unless told otherwise.

Local env: deps live in a **venv at `.venv/`** (Python 3.14, torch 2.12 cu13) — invoke as
`.venv/bin/python` or put `.venv/bin` on PATH; `scripts/*.sh` call bare `python`. GPU is a
2 GB MX550 (~1.6 GB usable). CIFAR-10 is cached at `data/_cache/` (git-ignored, like `.venv/`).

The authored `cifar10_2gb.yaml` does **not** run as-is here — two blockers, both handled:
- **`amp: true` → NaN.** fp16 makes the selective-scan SSM loss NaN. Real runs use
  `--set amp=false` (and `cifar10_big.yaml` ships with `amp: false`).
- **Full-subset eval → OOM** (killed VS Code twice). The eval is now **memory-bounded**:
  attacks/forwards run in mini-batches via the `eval.attack_batch` knob
  (`_cat_attack`/`_robust_acc`/`_purify_batched`/`_n_eval_batched` in `run_pipeline.py`).
  Math-equivalent to the original; this is what lets `eval.subset>=1000` fit on a small GPU.

Beware: the smoke config has `reuse_ckpt: false` and writes to the same `results/ckpts/`,
so **running smoke clobbers real checkpoints** — point smoke at a separate `out_dir`. For
long runs, launch detached (`setsid nohup … &`) so an editor/agent teardown doesn't kill them.

## Architecture / big picture

The codebase is a linear pipeline assembled in `experiments/run_pipeline.py:main`. To
understand any part, start there — it wires every module together in execution order:

1. **`data/datasets.py`** — CIFAR-10/100 via torchvision, with a **synthetic fallback**
   that auto-engages when the dataset can't be downloaded (this is what makes the smoke
   run offline). `dataset: synthetic` forces it.
2. **`classifier/`** — `VisionMamba` (patch-embed → bidirectional SSM blocks → mean-pool
   → linear head) in `model.py`, built on a **pure-PyTorch selective-scan SSM** in
   `ssm.py` (no custom CUDA kernels, so it runs on CPU / tiny GPUs). `SmallCNN` is the
   matched-scale comparator. `sensitivity.py` runs the **H1 B/C-vs-Δ probe** via
   `model.set_probe(...)`, which injects noise into the input-dependent SSM projections.
3. **`purifier/`** — `unet.py` (denoiser) + `diffusion.py` (`GaussianDiffusion`, with
   `purify_single_step` and `purify_ddim`) + `modules.py` (`structure_preserve`,
   `frequency_filter`). `purifier.py` is the key abstraction: one `Purifier.mode`
   selects the defense, and `DefendedModel` = purifier → classifier as a single
   stochastic module that attacks target.
4. **`attacks/`** — `gradient.py` (FGSM/PGD), `adaptive.py` (`eot_pgd`, `bpda_pgd`),
   `blackbox.py` (Square, transfer), `eval_harness.py` (`n_evaluation` for the
   resubmit/stochastic-defense check).
5. **`figures/make_figures.py`** + **`paper/build_tables.py`** — turn `results/` into
   PNGs and LaTeX, consumed by `paper/main.tex`.

### The five configurations (the spine of everything)

`CONFIGS` in `run_pipeline.py` maps experiment IDs to `Purifier.mode` strings, and
`Purifier._core` implements each. This mapping is load-bearing — keep it consistent
across the purifier, the pipeline, the figures, and the paper:

| ID | mode | meaning |
|----|------|---------|
| C0 | `none` | undefended classifier (identity purify) |
| C1 | `standard` | multi-step DDIM purification |
| C2 | `accelerated` | single-/few-step purification (`accel_steps`) |
| C3 | `structural` | accelerated + edge/structure preservation |
| C4 | `full` | frequency pre-filter + accelerated + structural (**proposed method**) |

### Two things that are easy to get wrong

- **`differentiable` flag.** `Purifier.purify(x, differentiable=...)` and
  `DefendedModel.forward(x, differentiable=...)` must keep the graph (`True`) for adaptive
  attacks (EOT-PGD) and drop it (`False`, `no_grad`) for clean/robust *measurement*. The
  pipeline relies on this distinction; don't collapse it.
- **The provenance / paper-scale gate.** `run_pipeline.py` computes
  `paper_scale = (dataset != synthetic) and eval.subset >= 1000`. Until that's true,
  every output is loudly flagged as a draft: `results/PROVENANCE.txt`, a `provenance`
  block in `results.json`, watermarked figures, and a red DRAFT banner in the PDF. This
  is an intentional integrity guardrail — **do not weaken or bypass it**, and do not
  treat small/synthetic numbers as findings.

## Configs

Three configs: `configs/smoke.yaml` (CPU, synthetic, seconds-to-minutes),
`configs/cifar10_2gb.yaml` (real CIFAR-10, sized for a ~2 GB GPU — proof-of-correctness),
and `configs/cifar10_big.yaml` (full-scale for a large GPU: full 10k test set, longer-
trained purifier, larger model, full attack budget; run via `scripts/run_big.sh`). To go
paper-scale, scale up `classifier.d_model`/`depth`, `purifier.base_channels`/`epochs`,
and especially `eval.subset` to ≥1000 (ideally the full 10k test set), and set
`eval.attack_batch` to bound eval memory. Note `eot_on_standard: false` in the 2 GB config
falls back to BPDA+Square on the heavy multi-step purifier to avoid OOM — flip on (as
`cifar10_big.yaml` does) only with VRAM headroom.

## Conventions

- Single CLI pattern everywhere: `python -m <pkg>.<module> --config <yaml> [--set k=v ...]`,
  via `common/config.py` (`base_arg_parser`, `load_config`, attribute-access `Config`).
- Images are `[0,1]` tensors in the pipeline; `diffusion.py` converts to/from `[-1,1]`
  internally (`_to_model`/`_from_model`).
- Optional deps degrade gracefully: missing `lpips` → `"na"`, missing `thop` → param-count
  fallback. Don't make them hard requirements.
- This is **defensive** research: attacks exist only to evaluate/harden the defense on
  public benchmarks (test-time evasion threat model; backdoors/training-time threats are
  out of scope). Results and paper discussion are written only against real run numbers —
  never fabricate values or hand-edit the auto-injected numbers in the paper.
