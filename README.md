# Vision Mamba Purification

**Adversarial Robustness of Vision Mamba via Accelerated Diffusion Purification**

A reproducible research package: a deployable, accelerated diffusion/consistency purification defense for
Vision Mamba / VMamba (SSM) image classifiers, evaluated under current best-practice adaptive attacks.

---

## Status

The package is turnkey: one command runs everything and every output lands in place.

```bash
bash scripts/setup.sh        # install deps (use the CUDA torch build on your GPU box)
bash scripts/run_all.sh      # train -> evaluate -> figures -> tables -> paper/main.pdf
```

This produces, in the right directories:
- `results/results.csv`, `results/results.json`, `results/PROVENANCE.txt`
- `figures/*.png`
- `paper/main.pdf`  (compiled IEEE paper, 6 pages)

`scripts/run_smoke.sh` does the same on CPU with synthetic data in minutes, to verify the
whole toolchain (including the compiled PDF) before a real run.

**Integrity guardrails (built in).** Until a run is *paper-scale* (a real dataset **and**
an evaluation subset of >=1000 images), every output self-identifies as a draft:
`PROVENANCE.txt` + a `provenance` block in `results.json` carry a loud warning, every
figure is watermarked "SMOKE - NOT VALID RESULTS", and `paper/main.pdf` shows a red
DRAFT banner. Numeric values in the paper auto-inject from `results/` and are placeholders
until then. Raise `eval.subset` in `configs/cifar10_2gb.yaml` to >=1000 (ideally the full
10k test set) and scale the model for paper-scale outputs.

## Larger-GPU / full-scale run (this branch: `main_big`)

`main` carries a tractable, *undertrained* PAPER-SCALE CANDIDATE run produced on a 2 GB
laptop GPU (see `RUN_SUMMARY.pdf`). This branch adds a full-scale path for a bigger GPU
(target >= ~16 GB VRAM):

```bash
bash scripts/run_big.sh      # full 10k test set + full adaptive-attack budget, then build the PDF
```

It uses `configs/cifar10_big.yaml`: full CIFAR-10 test set (`eval.subset=10000`), a longer-
trained purifier (the main lever for real robustness), a larger classifier, and the full
attack budget (`eot_on_standard=true`). The adversarial eval is **memory-bounded**
(mini-batched via `eval.attack_batch`), so the full subset is safe — scale `batch_size` /
`eval.attack_batch` / model size to your VRAM. AMP stays **off** (fp16 makes the
selective-scan SSM loss NaN); keep it off unless fp16 stability is addressed.

## Repository layout

```
VisionMambaPurification/
├── RESEARCH_DESIGN.md     # Phase-1 deliverable (read this first)
├── README.md              # this file
├── data/                  # dataset prep scripts + cached splits (Phase 2)
├── classifier/            # Vision Mamba / VMamba + ViT/CNN comparators (Phase 2)
├── purifier/              # diffusion + accelerated/consistency purification, structure & frequency modules (Phase 2)
├── attacks/               # FGSM, PGD, CW, AutoAttack, Square, transfer, BPDA, EOT, frequency attacks (Phase 2)
├── experiments/           # end-to-end pipelines, sweeps, ablations (Phase 2–3)
├── configs/               # one YAML per run; logged with results (Phase 2)
├── scripts/               # entry points that reproduce each table/figure (Phase 2–3)
├── figures/               # rendered, publication-quality figures (Phase 3)
├── results/               # raw outputs + CSV summaries (Phase 3)
└── paper/                 # IEEEtran main.tex + references.bib (Phase 3)
```

## The five configurations compared (the spine of the study)

| ID | Configuration | Isolates |
|----|---------------|----------|
| C0 | Clean Vision Mamba (undefended) | clean acc + robust-acc floor |
| C1 | + standard multi-step purification | effect of purification |
| C2 | + accelerated (consistency/few-step) purification | effect of acceleration |
| C3 | + structural / edge preservation | clean-accuracy recovery |
| C4 | **proposed full method** (+ frequency-aware alignment) | effect of frequency module |

## How robustness will be evaluated (so the numbers are trustworthy)

Purification defenses have a documented history of *over-stated* robustness under weak evaluation. This
package uses the protocol the methodology literature now recommends:

- **PGD + EOT on direct/surrogate gradients** of the full pipeline (not BPDA-only, which *under*-estimates
  the attacker for diffusion purification — Lee & Kim 2023).
- **N-evaluation** to expose the resubmit risk of a stochastic defense (DiffHammer 2024).
- **Black-box (Square) and transfer** cross-checks that do not depend on gradient quality.
- Every robustness number is reported with the attack, the budget, and the compute it cost.

## Hardware

Designed for a single consumer GPU (target 16–24 GB VRAM). CIFAR-10/100 are fully runnable end-to-end.
ImageNet is used only via pretrained classifiers, pretrained generative models, and a fixed validation
subset; full ImageNet-scale generative training is out of scope and is declared as a limitation.

## Use of AI assistance (disclosure)

This package is being developed with AI assistance (Claude) for code scaffolding, literature
organisation, and drafting. The research design, experiment execution, analysis of real results, and final
claims are the authors'. The results/discussion sections of the paper will be written only after the
experiments are actually run, against the real numbers. AI assistance will be disclosed in the paper in
line with IEEE policy; the text is not engineered to defeat AI-detection tools, and no results are
fabricated.

## Scope and ethics

This is defensive adversarial-robustness research. The attack implementations exist to *evaluate and
harden* a defense (standard practice in the field) on standard public benchmarks. The threat model is
test-time evasion; training-time threats such as backdoors are explicitly out of scope.
