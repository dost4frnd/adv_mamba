#!/usr/bin/env bash
# Full end-to-end smoke test (CPU, synthetic data, minutes): verifies the WHOLE
# toolchain including the compiled PDF. Outputs are watermarked / banner-flagged
# as NOT paper-scale on purpose.
set -e
cd "$(dirname "$0")/.."
python -m experiments.run_pipeline --config configs/smoke.yaml
bash scripts/make_paper.sh
echo "smoke complete -> results/, figures/*.png, paper/main.pdf (DRAFT-banner)"
