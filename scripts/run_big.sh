#!/usr/bin/env bash
# Full end-to-end on a LARGER GPU (>= ~16 GB): train -> evaluate (full 10k,
# full adaptive-attack budget) -> figures -> tables -> compiled PDF.
#
# This is the heavy counterpart to scripts/run_all.sh. Expect a long run.
# Edit configs/cifar10_big.yaml to match your VRAM (batch_size, eval.attack_batch,
# model size). The eval is memory-bounded (mini-batched), so the full 10k subset
# is safe; raise eval.attack_batch for speed on big GPUs.
set -e
cd "$(dirname "$0")/.."
python -m experiments.run_pipeline --config configs/cifar10_big.yaml "$@"
bash scripts/make_paper.sh
echo
echo "================================================================"
echo "DONE (big-GPU run). Outputs:"
echo "  results/results.csv , results/results.json , results/PROVENANCE.txt"
echo "  figures/*.png"
echo "  paper/main.pdf"
echo "================================================================"
