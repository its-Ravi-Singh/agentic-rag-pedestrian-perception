#!/bin/bash
#SBATCH --job-name=apr_run
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
# pass your group with sbatch --account=<group> if ccr asks for it

# full run on ccr: cache with the adapters in configs/adapters.yaml, then
# baseline, calibration, router and the agent on the official jaad splits
#   sbatch scripts/run_ccr.sh test   -> 2 val videos only, to check everything works
#   sbatch scripts/run_ccr.sh        -> full run
# TAG = output folder name so a new run doesnt overwrite the old one

# default python3 on ccr is already 3.10 so no module needed,
# put module names here if the venv was made with one
PY_MODULE=""

set -e
cd $SLURM_SUBMIT_DIR
if [ -n "$PY_MODULE" ]; then module load $PY_MODULE; fi
source venv/bin/activate
export PYTHONPATH=$PWD/src
export HF_HUB_OFFLINE=1  # vit is downloaded on the login node before

# ccr python has its own libc so it cant find the gpu driver by itself
# link only the nvidia files, adding the whole system folder crashes python
NV=/tmp/nvlib_$SLURM_JOB_ID
mkdir -p $NV
for f in /usr/lib/x86_64-linux-gnu/libcuda.so* /usr/lib/x86_64-linux-gnu/libnvidia-ml.so* /usr/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so* /usr/lib/x86_64-linux-gnu/libnvidia-nvvm.so*; do
    ln -sf $f $NV/
done
export LD_LIBRARY_PATH=$NV:$LD_LIBRARY_PATH

TAG=${TAG:-old_adapters}
CACHE=Generated_Data/cache_$TAG

nvidia-smi
# stop here if torch cant see the gpu, otherwise it runs on cpu for hours
python -c "import torch; print('cuda', torch.cuda.is_available()); assert torch.cuda.is_available()"

if [ "$1" == "test" ]; then
    python scripts/cache_features.py --split val --max-videos 2 --out Generated_Data/cache_check
    echo "test run ok"
    exit 0
fi

# 1. normal run, all 8 adapters on every frame (the only gpu part)
for s in train val test; do
    python scripts/cache_features.py --split $s --stride 5 --out $CACHE
done

# 2. everything below only reads the cache
python scripts/eval_baseline.py --split test --cache $CACHE
python scripts/fit_calibration.py --cache $CACHE
python scripts/train_router.py --cache $CACHE
python scripts/run_agent.py --cache $CACHE --split test

cp -r Generated_Data/results Generated_Data/results_$TAG
cp -r Generated_Data/models Generated_Data/models_$TAG
echo "all done, results in Generated_Data/results_$TAG"
