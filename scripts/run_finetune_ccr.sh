#!/bin/bash
#SBATCH --job-name=apr_ft
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
# pass your group with sbatch --account=<group> if ccr asks for it

# new adapter per attribute on train videos only, best epoch on val, test once
# needs the crops from run_extract_ccr.sh

set -e
cd $SLURM_SUBMIT_DIR
source venv/bin/activate
export PYTHONPATH=$PWD/src
export HF_HUB_OFFLINE=1

# same gpu driver fix as run_ccr.sh
NV=/tmp/nvlib_$SLURM_JOB_ID
mkdir -p $NV
for f in /usr/lib/x86_64-linux-gnu/libcuda.so* /usr/lib/x86_64-linux-gnu/libnvidia-ml.so* /usr/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so* /usr/lib/x86_64-linux-gnu/libnvidia-nvvm.so*; do
    ln -sf $f $NV/
done
export LD_LIBRARY_PATH=$NV:$LD_LIBRARY_PATH

nvidia-smi
python -c "import torch; print('cuda', torch.cuda.is_available()); assert torch.cuda.is_available()"

# quick check on a few rows first so a bug does not waste hours
python -u scripts/finetune_adapters.py --attrs look --epochs 1 --max-rows 256 --out Generated_Data/models/finetuned_check
rm -rf Generated_Data/models/finetuned_check

python -u scripts/finetune_adapters.py
rm -rf $NV
echo "all done"
