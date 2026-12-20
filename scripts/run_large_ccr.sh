#!/bin/bash
#SBATCH --job-name=apr_large
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --gres=gpu:1
#SBATCH --constraint="V100|A100|H100"
#SBATCH --cpus-per-task=10
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --array=0-5
#SBATCH --output=logs/%x_%A_%a.out
# pass your group with sbatch --account=<group> if ccr asks for it

# one gpu job per question: dinov2 large (or clip large) + lora, trained on train videos, epoch picked on val
# density and time of day are already at 100 percent so they are skipped

ATTRS=(action look cross occlusion weather road_presence)
ATTR=${ATTRS[$SLURM_ARRAY_TASK_ID]}

set -e
cd $SLURM_SUBMIT_DIR
source venv/bin/activate
export PYTHONPATH=$PWD/src
export HF_HUB_OFFLINE=1
# same gpu driver fix as run_ccr.sh
NV=/tmp/nvlib_${SLURM_JOB_ID}
mkdir -p $NV
for f in /usr/lib/x86_64-linux-gnu/libcuda.so* /usr/lib/x86_64-linux-gnu/libnvidia-ml.so* /usr/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so* /usr/lib/x86_64-linux-gnu/libnvidia-nvvm.so*; do
    if [ -e "$f" ]; then ln -sf $f $NV/; fi
done
export LD_LIBRARY_PATH=$NV:$LD_LIBRARY_PATH

nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch; assert torch.cuda.is_available()"
# BACKBONE=clip LR=2e-4 for the second expert
python -u scripts/finetune_large.py --attr $ATTR --backbone ${BACKBONE:-dino} --lr ${LR:-3e-4} --workers 9
rm -rf $NV
echo "all done"
