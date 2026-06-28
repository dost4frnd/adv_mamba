#!/usr/bin/env bash
# ONE COMMAND, everything: train -> evaluate -> figures -> tables -> compiled PDF.
# Real run on a single GPU with CIFAR-10. Edit configs/cifar10_2gb.yaml to scale up;
# raise eval.subset to >=1000 (ideally the full 10k test set) for paper-scale,
# un-watermarked figures and a PDF without the DRAFT banner.
set -e
cd "$(dirname "$0")/.."
python -m experiments.run_pipeline --config configs/cifar10_2gb.yaml
bash scripts/make_paper.sh
echo
echo "================================================================"
echo "DONE. Outputs:"
echo "  results/results.csv , results/results.json , results/PROVENANCE.txt"
echo "  figures/*.png"
echo "  paper/main.pdf"
echo "================================================================"
