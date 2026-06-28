# Research Design

**Project title:** Adversarial Robustness of Vision Mamba via Accelerated Diffusion Purification

**Document status:** Phase 1 — research design (pre-implementation). Code, experiments, and the paper
follow in later phases. Numbers, tables, and figures referenced here are placeholders to be filled after
the experiments are run.

**Scope note on hardware:** the entire plan is written so that it is executable on a single high-end
workstation or laptop (one consumer GPU, e.g. 16–24 GB VRAM). CIFAR-10 and CIFAR-100 are treated as
first-class, fully-runnable benchmarks. ImageNet is included only through pretrained classifiers,
pretrained generative models, and a fixed validation subset (ImageNet-100 or a 5k-image ImageNet-1K
validation slice). Full ImageNet-scale diffusion training is explicitly out of scope and is declared as
such in the paper's Limitations section.

---

## 0. One-paragraph summary

We study whether accelerated diffusion-based purification is a viable, deployable defense for Vision
Mamba / VMamba-style State Space Model (SSM) image classifiers, and we evaluate it under the current
best-practice adaptive attack protocol rather than the weak protocols that have historically inflated
purification results. The work is deliberately *integrative and analytical* rather than a claim of a new
generative primitive: single-step / few-step purification already exists, and the robustness of Vision
Mamba has begun to be characterised. What is missing, and what we provide, is (i) a purifier co-designed
with the *specific* vulnerability structure of SSM vision backbones, (ii) a controlled analysis of how
much purification helps an SSM backbone relative to a Transformer/CNN backbone at matched compute, and
(iii) an evaluation that uses direct/surrogate gradients with PGD+EOT and N-evaluation so that the
reported robustness is trustworthy.

---

## 1. Motivation and problem context

### 1.1 Vision Mamba in one page
State Space Models adapted to vision — Vision Mamba (Vim) and VMamba — replace quadratic self-attention
with a selective scan that has near-linear complexity in the number of tokens. The core recurrence over a
scanned token sequence is

```
h_t = A_bar * h_{t-1} + B_bar * x_t           (state update)
y_t = C * h_t + D * x_t                         (readout)
```

where the selective mechanism makes the discretised parameters (Δ, B, C) input-dependent. VMamba adds a
2-D / multi-directional cross-scan so that each spatial location is reached from several scan orders. The
appeal is throughput and memory: linear-time sequence modelling with global receptive field, which is
attractive for high-resolution or latency-sensitive deployment. That same deployment setting is exactly
where adversarial robustness and *inference cost of the defense* both matter, which motivates the
acceleration angle of this project.

### 1.2 Adversarial vulnerability is the default, not the exception
Standard-trained deep classifiers are vulnerable to small, often imperceptible, input perturbations
(Szegedy et al. 2014; Goodfellow et al. 2015). There is no prior reason Vision Mamba is exempt, and the
emerging literature confirms it is not (Section 3). The deployment-relevant question is therefore not
"is it vulnerable" (it is) but "what is the most efficient defense that survives a *competent, adaptive*
attacker."

### 1.3 The cost problem with purification
Diffusion-based purification (DiffPure; Nie et al. 2022) noises an input to an intermediate timestep and
denoises it back, pulling an off-manifold adversarial example toward the clean data manifold before
classification. It is attractive because it is plug-and-play (no classifier retraining) and generalises
across unseen attacks. Its practical problem is latency: the reverse process is multi-step, so each
classified image pays for many network evaluations. For an SSM backbone whose entire selling point is
efficiency, bolting on a slow purifier negates the architectural advantage. This tension — *the most
attractive backbone for efficient deployment paired with the least efficient mainstream defense* — is the
gap the project targets.

---

## 2. Research questions

- **RQ1 (vulnerability characterisation).** Under a matched threat model and matched perturbation budget,
  how vulnerable is a standard-trained Vision Mamba / VMamba classifier relative to comparably-sized ViT
  and CNN baselines, and does the vulnerability concentrate in the SSM-specific components (the
  input-dependent B and C projections)?

- **RQ2 (defense efficacy).** Does diffusion purification restore meaningful *robust* accuracy for an SSM
  backbone under a correctly-implemented adaptive attack (PGD+EOT on direct/surrogate gradients), and at
  what clean-accuracy cost?

- **RQ3 (acceleration).** How much of the robustness of full multi-step purification is retained by
  few-step / consistency-model purification, and where does the method sit on the latency–robustness
  Pareto frontier? Is single-step purification enough, or is there a measurable robustness gap that buys
  back latency?

- **RQ4 (structural preservation).** Does edge-/structure-conditioned purification reduce the
  clean-accuracy penalty that purification imposes (from over-smoothing), without opening a new attack
  surface?

- **RQ5 (frequency awareness).** Adversarial perturbations under L∞ attacks tend to carry disproportionate
  high-frequency energy. Does a frequency-aware filtering / alignment step add robustness against
  high-frequency attacks, and is that benefit retained once the attacker is allowed to adapt in the
  frequency domain?

- **RQ6 (architecture–defense interaction).** Is the *marginal* benefit of purification different for an
  SSM backbone than for a Transformer/CNN backbone at matched compute? In other words, does purification
  interact with the scan-based representation in a way that is not visible when the protected model is a
  ResNet/WideResNet/ViT, as in most prior purification papers?

---

## 3. Literature gap analysis

This section is written to be honest about what already exists, because the novelty of the project rests
entirely on the *gap between* these existing pieces, not on re-inventing any one of them.

### 3.1 Robustness of Vision Mamba — already partially characterised
Recent studies analyse the adversarial robustness of VMamba and find a genuinely *mixed* picture:
VMamba can be **more robust than Transformer counterparts, especially at small model scale**, yet its
robustness **degrades as the model is scaled up**, and it is susceptible to both whole-image (FGSM, PGD)
and patch-based (Patch-Fool–style) attacks (Understanding Robustness of Visual State Space Models, 2024;
Mamba-in-Vision and Vision-Mamba surveys, 2024). Crucially for our design, this line of work identifies
the **B and C parameters of the SSM block as the principal vulnerability points, while the Δ parameter
plays a partly *defensive* role** against white-box attacks. Other work in different domains (e.g.
volumetric medical segmentation, 2024) finds Mamba-based models to be the *most* vulnerable of the
Conv/Transformer/Mamba families, underscoring that the answer is task- and scale-dependent. A separate
strand studies *backdoor* attacks on Vision Mamba (BadViM, 2025), which is a different threat model from
ours (training-time poisoning vs test-time evasion) but reinforces that SSM-specific security is an open
area.

**Gap:** this body of work characterises vulnerability but does **not** propose a *defense* tailored to
the identified SSM weak points, and it does not study test-time purification for SSM backbones at all.

### 3.2 Diffusion purification — strong, but slow, and historically over-credited
DiffPure (Nie et al. 2022) established noising-then-denoising as a competitive test-time defense and,
importantly, advocated computing *full* gradients through the reverse process (via the adjoint method)
for honest adaptive evaluation. Predecessor purification ideas (PixelDefend, Song et al. 2018;
Defense-GAN, Samangouei et al. 2018) share the manifold-projection intuition with weaker generators.

**Gap / caution:** purification defenses have a documented history of *over-estimated* robustness when
evaluated with weak or mis-specified attacks. We treat this as a first-class design constraint
(Section 8), not an afterthought.

### 3.3 Accelerated purification — an active, crowded space (so not our novelty)
Single-step / few-step purification has been demonstrated repeatedly: ConsistencyPure (consistency models
for real-time purification), OSCP / Gaussian Adversarial Noise Distillation (CVPR 2025), CMAP
(consistency-model adversarial purification via latent-space optimisation), DBLP (noise-bridge
consistency distillation with a semantic-enhancement module), and one-step guided diffusion (OSGD). These
report one-to-two orders of magnitude speedups over DiffPure at comparable robustness.

**Gap:** every one of these protects a *conventional* classifier (ResNet / WideResNet / ViT). None studies
an SSM / Vision Mamba backbone, and none co-designs the purifier with SSM-specific vulnerabilities. We
therefore **adopt** accelerated purification as a tool and do **not** claim it as a contribution; the
contribution is its specialisation to, and analysis on, SSM backbones.

### 3.4 Frequency-aware robustness — known phenomenon, emerging defenses
The Fourier perspective on robustness (Yin et al. 2019) shows that perturbations and model sensitivities
have characteristic frequency signatures, and recent purification work observes that *uniform* noise
injection corrupts all frequency bands indiscriminately, harming semantic structure. Frequency-aware
purification is therefore an emerging idea, not a blank slate.

**Gap:** frequency-aware purification has not been combined with SSM backbones, whose scan-based mixing
may have its own frequency sensitivity profile; whether the two interact is unstudied.

### 3.5 Evaluation methodology — the part most papers get wrong
Obfuscated-gradients analysis (Athalye et al. 2018) introduced BPDA and EOT as the tools for evaluating
defenses that mask or randomise gradients. For diffusion purification specifically, Lee & Kim (2023)
showed that **BPDA alone *under*-estimates the attacker** — direct gradients of the defense process with
**PGD+EOT** are stronger, and they recommend PGD+EOT over AutoAttack for purification, while noting that
the adjoint method's fidelity depends on the numerical solver (they propose a surrogate process instead).
DiffHammer (NeurIPS 2024) further shows that naive EOT suffers a "gradient dilemma" from global gradient
averaging and that a single evaluation under-reports the *resubmit risk* of a stochastic defense,
motivating N-evaluation.

**Gap / opportunity:** much architecture-vs-defense work still evaluates with FGSM/PGD or AutoAttack only.
Applying the *current* best-practice protocol (PGD+EOT on direct/surrogate gradients, N-evaluation for
resubmit risk, plus black-box and transfer batteries as cross-checks) to the SSM-purification setting is
itself a methodological contribution, and it is what makes our robustness claims defensible.

### 3.6 The synthesised gap (one sentence)
No prior work pairs an accelerated diffusion/consistency purifier — co-designed with the identified
SSM-specific weak points and augmented with structural and frequency-aware preservation — with a Vision
Mamba backbone, and evaluates the combination under the current best-practice adaptive protocol with a
controlled architecture–defense interaction study.

---

## 4. Novelty: critical self-assessment

A reviewer's first question will be "DiffPure + consistency distillation + Vision Mamba = increment?"
We answer this head-on.

**What is NOT novel (and we will not claim it is):**
- Diffusion purification as a defense (DiffPure).
- Single-step / consistency-model purification (ConsistencyPure, OSCP, CMAP, DBLP, OSGD).
- The observation that adversarial perturbations are high-frequency (Yin et al. 2019).
- Edge/structure-conditioned generation as a concept.

**What IS defensible as a contribution:**
1. **SSM-specialised purification.** A purifier whose conditioning and frequency handling are chosen using
   the *published* vulnerability structure of SSM vision models (B/C sensitivity, Δ's protective role,
   scan-path propagation). To our knowledge this is the first defense designed *for* the SSM weak points
   rather than evaluated *on* them.
2. **Controlled architecture–defense interaction study (RQ6).** Holding the purifier fixed and swapping
   the protected backbone (Vision Mamba vs ViT vs CNN) at matched compute, to measure whether
   purification's marginal benefit is architecture-dependent. Prior purification papers vary the defense
   and fix a conventional backbone; we do the opposite, which is the scientifically interesting direction
   for an SSM-focused venue.
3. **Latency–robustness Pareto for deployable SSM inference.** A quantified frontier (per-image latency,
   FLOPs, memory vs robust accuracy) that tells a practitioner what a single-step vs few-step vs
   multi-step purifier actually costs when the backbone is already efficiency-optimised.
4. **Evaluation discipline as a deliverable.** A reusable, correctly-specified adaptive evaluation harness
   (PGD+EOT on direct/surrogate gradients, N-evaluation, black-box/transfer cross-checks) for the
   SSM-purification setting, which the field currently lacks.

**Honest framing for the paper.** The contribution is *integrative, analytical, and methodological*. We
will state explicitly that the building blocks are pre-existing and that the value is in the
specialisation, the controlled comparison, and the rigour. This framing is deliberately chosen because it
is the one that survives review; overclaiming a "new defense primitive" would not.

---

## 5. Hypotheses (falsifiable)

Each hypothesis maps to a research question and to a specific experiment/ablation, so that the paper can
report a clear pass/fail against pre-registered expectations.

- **H1 (→RQ1).** A standard-trained Vision Mamba classifier has near-zero robust accuracy under L∞ PGD at
  ε=8/255 (CIFAR) with no defense, comparable in *order of magnitude* to ViT/CNN baselines; ablating /
  perturbing the B and C projections changes attack success more than perturbing Δ. *Falsified if* SSM
  components show no differential sensitivity.

- **H2 (→RQ2).** Diffusion purification restores robust accuracy substantially above the undefended
  baseline under PGD+EOT with direct/surrogate gradients, at a measurable clean-accuracy cost (single-
  digit to low-double-digit percentage points). *Falsified if* robust accuracy under the *correct*
  adaptive attack collapses to the undefended level (which would indicate the apparent robustness was
  gradient masking).

- **H3 (→RQ3).** Few-step / consistency purification retains the majority of the robust accuracy of full
  multi-step purification while reducing per-image latency by roughly an order of magnitude; there exists
  a *non-zero* robustness gap that the Pareto frontier makes explicit. *Falsified if* acceleration is
  free (no gap) — which would itself be a notable positive result — or if acceleration destroys robustness.

- **H4 (→RQ4).** Structure/edge-conditioned purification recovers part of the clean-accuracy penalty
  relative to unconditioned purification at equal robustness. *Falsified if* it does not move clean
  accuracy, or if it measurably weakens robustness under adaptive attack.

- **H5 (→RQ5).** Frequency-aware filtering improves robustness specifically against high-frequency
  attacks, but a *frequency-adaptive* attacker (allowed to push energy into the preserved bands) recovers
  much of the lost attack success. *Falsified if* the frequency module is either useless or, implausibly,
  unbreakable by an adaptive frequency attack.

- **H6 (→RQ6).** The marginal robustness benefit of purification differs between the SSM backbone and the
  Transformer/CNN backbones at matched compute (effect size to be measured). *Falsified if* the benefit is
  statistically indistinguishable across architectures, which would mean purification is
  backbone-agnostic.

---

## 6. Threat model

We specify the threat model precisely because the credibility of every robustness number depends on it.

**Attacker goal.** Untargeted misclassification (primary); targeted misclassification reported as a
secondary, harder setting.

**Perturbation constraint.**
- Primary: L∞, ε = 8/255 on CIFAR-10/100; ε = 4/255 on ImageNet-subset (standard budgets).
- Secondary: L2, ε = 0.5 (CIFAR) for cross-norm sanity.

**Attacker knowledge — evaluated at three levels.**
1. **Full white-box, defense-aware (primary).** The attacker knows the classifier, the purifier, the
   defense pipeline, and the fact that purification is stochastic. This is the setting in which weak
   evaluation has historically given false security, so it is our headline setting.
2. **Black-box query-based.** Square Attack (score-based, gradient-free) — a cross-check that does not
   depend on gradient quality and therefore cannot be fooled by gradient masking.
3. **Transfer.** Adversarial examples crafted on a surrogate (undefended classifier and/or a different
   backbone) and transferred to the defended model — tests whether robustness is merely
   gradient-obfuscation that transfer attacks bypass.

**Adaptive-attack handling (the core of honest evaluation).**
- **EOT** over the purifier's randomness: the defended classifier is stochastic, so the attacker optimises
  the *expected* loss using multiple purification samples per gradient step.
- **Direct / surrogate gradients of the defense process**, following Lee & Kim (2023), because BPDA alone
  *under*-estimates the attacker for diffusion purification. We use full backprop through the sampler
  where memory permits (gradient checkpointing), and a surrogate process otherwise. BPDA is still reported
  as one (weaker) point of comparison so reviewers can see the spread.
- **N-evaluation / resubmit risk**, following DiffHammer (2024): because a stochastic defense may pass
  once and fail on resubmission, we report robustness under N independent purification draws, not a single
  draw.

**What the attacker cannot do (stated assumptions).** No access to the purifier's internal random seed at
inference time; no ability to modify model weights (that is a different, training-time threat — see
BadViM-style backdoors, which we explicitly exclude); perturbations are bounded and added in pixel space
(plus a frequency-domain attack variant for RQ5).

---

## 7. System assumptions and scope

- **Pretrained components.** We assume access to (a) a Vision Mamba / VMamba classifier (trained by us on
  CIFAR, pretrained weights for ImageNet-subset) and (b) a diffusion model and a consistency model for the
  relevant resolution. For CIFAR we can train or fine-tune the generative models on the workstation; for
  the ImageNet-subset we rely on publicly available pretrained generative checkpoints.
- **Compute envelope.** One consumer GPU (target 16–24 GB VRAM). All CIFAR experiments are fully runnable.
  ImageNet appears only via pretrained models + fixed validation subset; full ImageNet diffusion training
  is out of scope and declared as a limitation.
- **Determinism.** Fixed global seeds for data splits, model init, and attack RNG; the *defense* remains
  intentionally stochastic, but its seed stream is logged so that any single reported number is
  reproducible while the resubmit-risk analysis (varying the stream) is still possible.
- **Fair comparison.** Across the five compared configurations (Section 9), attack budgets, EOT sample
  counts, PGD steps, and evaluation subsets are held identical; compute is reported alongside robustness so
  that no method is flattered by an unequal budget.

---

## 8. Why Vision Mamba is vulnerable, and why purification is the right lever

### 8.1 Why an SSM vision backbone is vulnerable
1. **Universal off-manifold sensitivity.** Like any standard-trained classifier, the decision boundary sits
   close to natural inputs in some directions; a bounded perturbation crosses it (Szegedy 2014).
2. **Input-dependent selection amplifies perturbations.** The selective parameters (Δ, B, C) are functions
   of the input. A perturbation does not merely shift feature *magnitudes*; it perturbs the *gating /
   selection dynamics* themselves. The literature's finding that **B and C are the dominant vulnerability
   points** is consistent with this: the readout/projection that the state is multiplied through is a
   high-leverage place for an attacker.
3. **Sequential state propagation.** Because `h_t = A_bar h_{t-1} + B_bar x_t`, a perturbation injected at
   one scanned position influences the entire downstream state along that scan order. This gives
   perturbations a non-local reach that a purely local conv stencil would not.
4. **Δ as a partial brake.** The same literature finds Δ plays a *defensive* role under white-box attack.
   Design implication: a defense should aim to *reduce the attacker's leverage over B/C* and *preserve the
   stabilising behaviour associated with Δ* — which a manifold-projecting purifier, applied before the
   backbone ever sees the input, does generically, since it removes the off-manifold component that the
   selection mechanism would otherwise over-react to.
5. **Scale fragility.** Robustness reportedly degrades as VMamba scales up, so the deployment-relevant
   large models are precisely the ones that most need an external defense.

These are stated as *motivated hypotheses grounded in the literature*, and H1 is the experiment that tests
the B/C-vs-Δ sensitivity claim directly on our own models rather than taking it on faith.

### 8.2 Why purification, specifically
- **Plug-and-play, no retraining.** The SSM classifier is used as-is; the defense is a preprocessing stage.
  This matters because adversarial training of primitive Mamba models has reported *limited* benefit, so a
  test-time defense is an attractive alternative for this architecture family.
- **Attack-agnostic generalisation.** Purification removes the off-manifold component regardless of which
  attack produced it, which suits a setting where the threat is not known in advance.
- **It directly targets the failure mode.** The vulnerability is over-reaction to off-manifold input;
  manifold projection is the matched remedy.
- **The only real objection is cost** — which is exactly the objection the *accelerated* purifier answers,
  and the cost/robustness trade is what RQ3 quantifies.

---

## 9. Proposed method and the configurations we compare

### 9.1 The five compared configurations (the experimental backbone of the paper)
1. **C0 — Clean Vision Mamba.** Undefended SSM classifier. Establishes clean accuracy and the
   (near-zero) robust-accuracy floor.
2. **C1 — Vision Mamba + standard (multi-step) diffusion purification.** DiffPure-style; the "slow but
   strong" reference.
3. **C2 — Vision Mamba + accelerated purification.** Consistency-model / few-step / single-step
   purification; the efficiency play.
4. **C3 — Vision Mamba + structural-preservation purification.** C2 plus edge-/structure conditioning to
   recover clean accuracy.
5. **C4 — Proposed full method.** C2 + structural preservation + frequency-aware alignment, with the
   conditioning/frequency choices informed by SSM B/C/Δ sensitivity.

This ladder is designed so the ablation is *built into the configuration set*: C0→C1 isolates purification,
C1→C2 isolates acceleration, C2→C3 isolates structural preservation, C3→C4 isolates frequency awareness.

### 9.2 Purification module (design intent; implementation in Phase 2)
- **Base purifier:** forward-noise to an intermediate t*, reverse-denoise. t* is a key hyperparameter
  (too small → perturbation survives; too large → semantics destroyed) and gets its own sweep.
- **Accelerated path:** consistency-model single/few-step denoising distilled from the base diffusion
  model, so the reverse process is 1–4 network evaluations instead of dozens.
- **Structural-preservation module:** an edge/structure signal (classical Sobel/Canny and/or a learned
  extractor) conditions the denoiser or contributes a guidance term, to prevent over-smoothing. Design
  caution carried forward: the structure signal is itself extracted from a possibly-adversarial input, so
  we test whether it opens an attack surface (part of the adaptive evaluation).
- **Frequency-aware module:** a frequency-domain filtering/alignment step that attenuates the
  high-frequency band where adversarial energy concentrates while preserving semantically important
  bands. Design caution: a static frequency cutoff can be circumvented by a frequency-adaptive attacker,
  which H5 explicitly tests.
- **Semantic-preservation logic:** constraints / guidance keeping the purified output close to the input
  in semantic content (so robustness is not bought by destroying the image). Measured by LPIPS / SSIM /
  PSNR / FID between clean, adversarial, and purified images.

### 9.3 Vision Mamba module (design intent)
- Vision Mamba / VMamba baseline classifier with a clean forward/inference pipeline.
- Optional hybrid SSM baseline (a Transformer/CNN block mixed in) for the RQ6 interaction study, plus
  genuine ViT and CNN baselines as the matched-compute comparators.
- Complexity analysis (params, FLOPs, latency, memory) and a *sensitivity analysis* that perturbs B, C,
  and Δ separately to test the literature's vulnerability claim on our own models (H1).
- Scan-path / saliency visualisation where it is informative.

---

## 10. End-to-end architecture

### 10.1 Inference-time data flow (defended classification)
```
            ┌──────────────────────────────────────────────────────────────┐
 input x ─► │  (optional) frequency-aware pre-filter  ──►  attenuate HF band │
            └──────────────────────────────┬───────────────────────────────┘
                                           ▼
            ┌──────────────────────────────────────────────────────────────┐
            │  ACCELERATED PURIFIER                                          │
            │    forward-noise to t*  ─►  few-step / single-step reverse     │
            │    denoise  (consistency model)                               │
            │            ▲                                                   │
            │   structure / edge conditioning  (preserve fine detail)        │
            └──────────────────────────────┬───────────────────────────────┘
                                           ▼
                                    purified image x̂
                                           ▼
            ┌──────────────────────────────────────────────────────────────┐
            │  VISION MAMBA / VMamba CLASSIFIER  ──►  prediction ŷ           │
            └──────────────────────────────────────────────────────────────┘
```

### 10.2 Adaptive-evaluation data flow (how the attacker sees the system)
```
   attacker ──► crafts δ to maximise loss of the WHOLE pipeline (purifier ∘ classifier)
        │
        ├─ EOT: average gradients over K purification samples (handles stochastic defense)
        ├─ direct/surrogate gradients through the sampler (NOT BPDA-only) — Lee & Kim 2023
        ├─ N-evaluation: re-draw purification N times to expose resubmit risk — DiffHammer 2024
        └─ cross-checks: Square (black-box, gradient-free) + transfer (surrogate-crafted)
```

A rendered, publication-quality version of both diagrams is produced by `figures/` scripts in Phase 2.
Here they are ASCII so the design is self-contained.

---

## 11. Datasets

| Dataset | Role | Training feasible on workstation? | Notes |
|---|---|---|---|
| CIFAR-10 | Primary | Yes (classifier + generative models) | Headline results, full sweeps, all ablations |
| CIFAR-100 | Primary | Yes | Generalisation across class count |
| ImageNet-100 *or* ImageNet-1K 5k-val subset | Secondary | Classifier: pretrained; generative: pretrained | Scale check only; no full-scale generative training |

Budget standard: ε = 8/255 (L∞) for CIFAR, ε = 4/255 for the ImageNet-subset, L2 ε = 0.5 as a secondary
CIFAR cross-norm.

---

## 12. Metrics

- **Accuracy:** clean accuracy; robust accuracy (under each attack); attack success rate.
- **Efficiency:** per-image latency (purify + classify), FLOPs, peak GPU memory, throughput.
- **Generative/perceptual quality of purification:** FID (purified vs clean distribution), LPIPS, PSNR,
  SSIM (purified vs clean image) — these are what prevent "robustness by image destruction."
- **Robustness curves:** robust accuracy vs ε (attack strength), robust accuracy vs PGD steps, robust
  accuracy vs EOT sample count, robust accuracy vs N (resubmit draws).
- **Trade-off:** the latency–robustness and clean–robust Pareto frontiers across C0–C4.

A robustness number is only reported together with (a) the attack that produced it, (b) the attack budget,
and (c) the compute it cost, so the comparison is never apples-to-oranges.

---

## 13. Experimental plan

1. **Reproducibility scaffolding.** Fixed seeds, logged config (one config file per run), deterministic
   data splits, environment pinned (requirements + Docker in Phase 2).
2. **Baselines.** Train/obtain C0 classifiers (Vision Mamba + ViT + CNN matched-compute comparators);
   obtain generative models.
3. **Vulnerability study (RQ1/H1).** Full attack battery on C0; B/C/Δ sensitivity analysis.
4. **Defense sweeps (RQ2/RQ3/H2/H3).** Sweep t*, number of reverse steps, EOT samples; build C1 and C2;
   measure the latency–robustness frontier.
5. **Module ablations (RQ4/RQ5/H4/H5).** Add structural preservation (C3) and frequency awareness (C4);
   isolate each module's marginal effect; run the frequency-adaptive attack for H5.
6. **Interaction study (RQ6/H6).** Fix the purifier, swap the backbone (SSM vs ViT vs CNN) at matched
   compute, measure marginal robustness benefit per architecture.
7. **Adaptive-evaluation hardening.** For the headline configs, run PGD+EOT (direct/surrogate gradients),
   BPDA (as weaker reference), Square (black-box), and transfer; run N-evaluation for resubmit risk;
   report gradient-quality diagnostics (does robustness keep dropping as PGD steps / EOT samples / N
   increase, or does it plateau at a sane level — the latter is evidence *against* gradient masking).
8. **Profiling.** Latency / FLOPs / memory for every configuration.
9. **Automation.** Scripts that run everything, save raw outputs, and emit publication-quality figures,
   tables, and CSV summaries (Phase 2 deliverable H).

---

## 14. Anticipated reviewer concerns and how the design pre-empts them

| # | Likely reviewer concern | How this design answers it |
|---|---|---|
| 1 | "Purification robustness is just gradient masking." | PGD+EOT on direct/surrogate gradients (not BPDA-only) per Lee & Kim 2023; N-evaluation per DiffHammer 2024; black-box (Square) and transfer cross-checks that don't rely on gradient quality; gradient-quality diagnostics reported. This is the headline setting, not an appendix. |
| 2 | "Novelty — DiffPure + consistency models already exist." | Section 4 concedes the primitives are not new and locates novelty in SSM-specialised design, the controlled architecture–defense interaction study (RQ6), the deployable latency–robustness Pareto, and the evaluation harness. |
| 3 | "Acceleration surely costs robustness — is the comparison fair?" | We do not claim acceleration is free; H3 predicts a measurable gap and the Pareto frontier quantifies it. Compute is reported next to every robustness number. |
| 4 | "Frequency / edge modules are heuristics an adaptive attacker breaks." | H5 explicitly runs a frequency-adaptive attacker; structural conditioning is tested for whether it opens an attack surface. We report where these modules *fail*, not only where they help. |
| 5 | "Results won't generalise beyond CIFAR." | CIFAR-10 and CIFAR-100 plus an ImageNet-subset; multiple attacks, budgets, and both L∞ and L2. |
| 6 | "Did you tune on the test set?" | Held-out validation split for all hyperparameters; fixed seeds; test set touched once for final numbers. |
| 7 | "ImageNet claims without ImageNet-scale training." | Scope is stated up front (Section 7) and again in the paper's Limitations: ImageNet via pretrained models + fixed subset only. |
| 8 | "Is the SSM vulnerability claim just asserted?" | H1 tests B/C-vs-Δ sensitivity on our own models rather than citing it as given. |

---

## 15. Reproducibility plan

- One config file per experiment (YAML), logged with results.
- Fixed global seeds; deterministic cudnn where it does not distort timing; the defense's stochastic seed
  stream logged so single numbers reproduce and resubmit-risk is still measurable.
- Pinned environment: `requirements.txt` + Dockerfile (Phase 2).
- Deterministic dataset preparation scripts; fixed evaluation subsets for the expensive settings.
- `scripts/` entry points that reproduce each table and figure from raw outputs; CSV export of all numbers.
- Clear separation of `results/` (raw) from `figures/` (rendered) from `paper/` (typeset).

---

## 16. Risks and limitations (carried into the paper)

- **Evaluation is never "complete."** Even PGD+EOT + N-evaluation + black-box + transfer cannot prove
  robustness; we claim robustness *under the strongest attacks we run*, and we say so.
- **Stochastic-defense resubmit risk.** A purifier that passes once may fail on resubmission; we report
  N-evaluation rather than hiding behind a single favourable draw.
- **Compute ceiling.** No full ImageNet-scale generative training; the ImageNet story is a scale check,
  not a scale claim.
- **Heuristic modules.** Frequency/edge modules may be partially circumvented by adaptive attacks; this is
  reported as a finding, not suppressed.
- **Acceleration gap.** Single-step purification may leave a robustness gap vs multi-step; that is a
  trade-off we quantify, not a flaw we hide.

---

## 17. Mapping deliverables to phases

| Deliverable (from the brief) | Phase | Status |
|---|---|---|
| A. Research design | 1 | **This document** |
| B. Complete implementation (repo, code, Docker, requirements) | 2 | Skeleton created; code to follow |
| C. Purification module | 2 | Designed (§9.2); to implement |
| D. Vision Mamba module | 2 | Designed (§9.3); to implement |
| E. Attack module (FGSM/PGD/CW/AutoAttack/Square/transfer/BPDA/EOT/freq) | 2 | Designed (§6, §13); to implement |
| F. Experimental pipeline | 2–3 | Designed (§13); to implement |
| G. Explainability & figures | 3 | Figure list defined; scripts to follow |
| H. Results automation | 3 | Designed (§13.9); to implement |
| I. Publication package (IEEEtran `main.tex`, `references.bib`) | 3 | To follow; results inserted after runs |
| J. Bundled ZIP | each phase | This phase bundled now |

---

## 18. Key references (seed list; full BibTeX in `paper/references.bib`)

- Szegedy et al. *Intriguing Properties of Neural Networks.* ICLR 2014.
- Goodfellow et al. *Explaining and Harnessing Adversarial Examples (FGSM).* ICLR 2015.
- Madry et al. *Towards Deep Learning Models Resistant to Adversarial Attacks (PGD / AT).* ICLR 2018.
- Carlini & Wagner. *Towards Evaluating the Robustness of Neural Networks (CW).* IEEE S&P 2017.
- Athalye et al. *Obfuscated Gradients Give a False Sense of Security (BPDA, EOT).* ICML 2018.
- Croce & Hein. *Reliable Evaluation of Adversarial Robustness (AutoAttack).* ICML 2020.
- Andriushchenko et al. *Square Attack.* ECCV 2020.
- Yin et al. *A Fourier Perspective on Model Robustness.* NeurIPS 2019.
- Ho et al. *Denoising Diffusion Probabilistic Models (DDPM).* NeurIPS 2020.
- Song et al. *Score-Based Generative Modeling through SDEs.* ICLR 2021.
- Song et al. *Consistency Models.* ICML 2023.
- Nie et al. *DiffPure: Diffusion Models for Adversarial Purification.* ICML 2022.
- Lee & Kim. *Robust Evaluation of Diffusion-Based Adversarial Purification.* ICCV 2023.
- *DiffHammer: Rethinking the Robustness of Diffusion-Based Adversarial Purification.* NeurIPS 2024.
- *ConsistencyPure: Consistency Models for Realtime Adversarial Purification.* (IEEE).
- *OSCP / Instant Adversarial Purification with Adversarial Consistency Distillation.* CVPR 2025.
- *CMAP: Adversarial Purification by Consistency-aware Latent Space Optimization.* 2024.
- Gu & Dao. *Mamba: Linear-Time Sequence Modeling with Selective State Spaces.* 2023.
- Zhu et al. *Vision Mamba (Vim).* ICML 2024.
- Liu et al. *VMamba: Visual State Space Model.* NeurIPS 2024.
- *Understanding Robustness of Visual State Space Models for Image Classification.* 2024.
- *BadViM: Backdoor Attack against Vision Mamba.* 2025 (excluded threat model; cited for completeness).

*(Exact volumes/pages and any corrections are finalised in `references.bib` during Phase 3.)*
