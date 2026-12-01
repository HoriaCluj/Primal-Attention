#!/bin/bash -l
# Spectra of the three finished ImageNet-1K runs (final-epoch checkpoint.pth) and of the official DeiT-S weights, on
# 1,000 ImageNet-1K val images (the first file of each class), as spectra.slurm does for ImageNet-100.
# Evaluation only, 1 H100 (about 37,500 credits per hour); the ImageNet-100 version took 34 min.
# Pass the credit account on the command line (~/.bashrc sets SBATCH_ACCOUNT):
#   cd analysis/imagenet1k_eta_ablation/jobs && sbatch --account=<credit account> --export=ALL spectra_in1k.slurm
# Runs whose .npz already exists are skipped, so a resubmitted job continues where the last one stopped.
#
#SBATCH --clusters=wice
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=187200m
#SBATCH --time=02:00:00
#SBATCH --job-name=spectra_in1k
#SBATCH --output=%x_%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/../../imagenet100_eta_ablation/jobs/common.sh"
activate_env
require_data "$IMAGENET1K_DIR"

HERE="$REPO_DIR/analysis/imagenet100_eta_ablation"
OUT="$WORK_DIR/spectra_in1k"
mkdir -p "$OUT" "$SAVE_DIR/spectra_in1k"
spectra() {   # name model checkpoint
    if [ -f "$OUT/$1.npz" ]; then echo "already done: $1"; return; fi
    python "$HERE/figure1_spectra.py" --model "$2" --checkpoint "$3" --name "$1" \
        --data-path "$IMAGENET1K_DIR" --images-per-class 1 --out "$OUT"
    cp "$OUT/$1.npz" "$OUT/$1_images.txt" "$SAVE_DIR/spectra_in1k/"
}
spectra deit_seed0 deit "$WORK_DIR/runs_in1k/deit_seed0/checkpoint.pth"
spectra primal_eta0.05_seed0 primal_plus "$WORK_DIR/runs_in1k/primal_eta0.05_seed0/checkpoint.pth"
spectra primal_eta0.5_seed0 primal_plus "$WORK_DIR/runs_in1k/primal_eta0.5_seed0/checkpoint.pth"
# Reference only; needs internet on the compute node to fetch the weights, so a failure here is not fatal.
spectra deit_official deit_official "$DEIT_S_URL" || echo "official DeiT-S spectra failed (no internet on the node?)"
echo "Done: $SAVE_DIR/spectra_in1k"
