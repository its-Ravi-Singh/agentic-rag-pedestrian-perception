#!/bin/bash
#SBATCH --job-name=apr_agent_ft
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --output=logs/%x_%j.out
# pass your group with sbatch --account=<group> if ccr asks for it

# same agent run as run_ccr.sh but with the finetuned adapters from configs/adapters_ft.yaml
# cache comes from the saved crops so the adapters see the same images as in training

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

TAG=${TAG:-ft}
CACHE=Generated_Data/cache_$TAG

nvidia-smi
python -c "import torch; print('cuda', torch.cuda.is_available()); assert torch.cuda.is_available()"

# scripts below write into the same results folder so keep a copy of the old one
if [ ! -d Generated_Data/results_before_ft ]; then
    cp -r Generated_Data/results Generated_Data/results_before_ft
    cp Generated_Data/models/router.pt Generated_Data/results_before_ft/
fi

# density label is just the box count so the agent gets a count tool for it
python -u scripts/cache_from_crops.py --config adapters_ft.yaml --density-tool --train-stride 6 --out $CACHE

python scripts/eval_baseline.py --split test --cache $CACHE
python scripts/fit_calibration.py --cache $CACHE
python scripts/train_router.py --cache $CACHE
python scripts/run_agent.py --cache $CACHE --split test
python scripts/run_curve.py --cache $CACHE --split test

mkdir -p Generated_Data/results_$TAG
cp Generated_Data/results/*.csv Generated_Data/results/*.json* Generated_Data/results_$TAG/
cp Generated_Data/models/router.pt configs/adapters_ft.yaml Generated_Data/results_$TAG/

python scripts/train_rl.py --cache $CACHE --eval-split test
cp Generated_Data/results/curve_rl_test.csv Generated_Data/results_$TAG/
rm -rf $NV
echo "all done, results in Generated_Data/results_$TAG"
