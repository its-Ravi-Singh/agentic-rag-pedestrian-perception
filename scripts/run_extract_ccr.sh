#!/bin/bash
#SBATCH --job-name=apr_crops
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
# pass your group with sbatch --account=<group> if ccr asks for it

# cpu only, save crops once so finetuning doesnt decode video every epoch
# train every 3rd frame, val and test every 5th frame (same frames as the cache)

set -e
cd $SLURM_SUBMIT_DIR
source venv/bin/activate
export PYTHONPATH=$PWD/src

python -u scripts/extract_crops.py --workers 8
du -sh Generated_Data/crops
echo "crops done"
