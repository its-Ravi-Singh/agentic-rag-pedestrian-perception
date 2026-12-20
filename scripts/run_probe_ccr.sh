#!/bin/bash
#SBATCH --job-name=apr_probe
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# pass your group with sbatch --account=<group> if ccr asks for it

# clip and dinov2 features on the saved crops + one linear layer per question

set -e
cd $SLURM_SUBMIT_DIR
source venv/bin/activate
export PYTHONPATH=$PWD/src
export HF_HUB_OFFLINE=1

# same gpu driver fix as run_ccr.sh
NV=/tmp/nvlib_$SLURM_JOB_ID
mkdir -p $NV
for f in /usr/lib/x86_64-linux-gnu/libcuda.so* /usr/lib/x86_64-linux-gnu/libnvidia-ml.so* /usr/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so* /usr/lib/x86_64-linux-gnu/libnvidia-nvvm.so*; do
    if [ -e "$f" ]; then ln -sf $f $NV/; fi
done
export LD_LIBRARY_PATH=$NV:$LD_LIBRARY_PATH

nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch; assert torch.cuda.is_available()"
python -u scripts/probe_backbones.py --workers 10
rm -rf $NV
echo "all done"
