#!/usr/bin/env bash
# Environment setup.
set -e
python -m pip install --upgrade pip
# Python deps. CPU wheels shown (fine for the smoke run). On your GPU box, install the
# CUDA build of torch that matches your driver from pytorch.org instead.
pip install torch torchvision numpy pyyaml matplotlib
# Optional but recommended: pip install lpips thop   # perceptual metric + FLOPs counting

echo
echo "For the COMPILED PDF (scripts/make_paper.sh) you also need a LaTeX toolchain with"
echo "the IEEEtran class. On Debian/Ubuntu:"
echo "  sudo apt-get install -y texlive-latex-recommended texlive-latex-extra \\"
echo "                          texlive-publishers texlive-fonts-recommended latexmk"
echo "Alternatively, skip local LaTeX and upload the paper/ folder to Overleaf"
echo "(IEEEtran is built in there). The pipeline + figures + tables work without LaTeX;"
echo "only the final PDF step needs it."
echo
echo "setup done."
