#!/bin/bash
#SBATCH --job-name=seg-train
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -e
source "$HOME/venvs/medimg/bin/activate"
echo "Virtual environment: $VIRTUAL_ENV"
nvidia-smi

CONFIG=${1:-configs/msd_spleen.yaml}
python scripts/train_segmentation.py --config "$CONFIG"
