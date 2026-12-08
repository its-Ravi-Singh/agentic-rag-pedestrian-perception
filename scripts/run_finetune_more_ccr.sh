#!/bin/bash
#SBATCH --job-name=apr_ft2
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --output=logs/%x_%j.out
# pass your group with sbatch --account=<group> if ccr asks for it

# second round of finetuning, tries a few settings and keeps the best one per attribute on val
# needs the crops from run_extract_ccr.sh and the first run from run_finetune_ccr.sh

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

# wider ped crops (30 percent pad) so the adapter sees some road, frames are not saved again
python -u scripts/extract_crops.py --pad 0.3 --peds-only --out Generated_Data/crops_ctx --workers 8

# quick check first so a bug does not waste the gpu time
python -u scripts/finetune_adapters.py --data Generated_Data/crops_ctx --attrs cross --epochs 1 --max-rows 256 --no-old --tag _check --out Generated_Data/models/ft_check
rm -rf Generated_Data/models/ft_check Generated_Data/results/finetune_results_check.csv Generated_Data/results/ft_probs_cross_check.npz

# lower lr and more epochs
python -u scripts/finetune_adapters.py --attrs action,look,cross --lr 2e-4 --epochs 8 --no-old --tag _lr2e-4 --out Generated_Data/models/ft_lr2e-4
# wider crops
python -u scripts/finetune_adapters.py --data Generated_Data/crops_ctx --attrs action,look,cross,occlusion --no-old --tag _ctx --out Generated_Data/models/ft_ctx
python -u scripts/finetune_adapters.py --data Generated_Data/crops_ctx --attrs action,look,cross --lr 2e-4 --epochs 8 --no-old --tag _ctx_lr2e-4 --out Generated_Data/models/ft_ctx_lr2e-4
# scene ones peaked early last time (road at epoch 2) so try a smaller lr
python -u scripts/finetune_adapters.py --attrs weather,road_presence --lr 2e-4 --no-old --tag _scene_lr2e-4 --out Generated_Data/models/ft_scene_lr2e-4

# best run per attribute on val goes into configs/adapters_ft.yaml
python scripts/pick_best.py
rm -rf $NV
echo "all done"
