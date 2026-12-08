#!/bin/bash
#SBATCH --job-name=apr_live
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=09:00:00
#SBATCH --output=logs/%x_%j.out
# pass your group with sbatch --account=<group> if ccr asks for it
# add --gres=gpu:1 to sbatch for a gpu worker, cpu works too just slower

# live demo worker: waits for videos in Generated_Data/live/inbox (sent by scripts/live_ui.py)
# and writes the result video into Generated_Data/live/outbox
#   sbatch scripts/run_live_ccr.sh                       -> worker for the day
#   ONCE=path/to/video.mp4 sbatch scripts/run_live_ccr.sh -> one video, then stop

set -e
cd $SLURM_SUBMIT_DIR
source venv/bin/activate
export PYTHONPATH=$PWD/src
export HF_HUB_OFFLINE=1

# same gpu driver fix as run_ccr.sh, skipped on cpu nodes
NV=/tmp/nvlib_$SLURM_JOB_ID
mkdir -p $NV
for f in /usr/lib/x86_64-linux-gnu/libcuda.so* /usr/lib/x86_64-linux-gnu/libnvidia-ml.so* /usr/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so* /usr/lib/x86_64-linux-gnu/libnvidia-nvvm.so*; do
    if [ -e "$f" ]; then ln -sf $f $NV/; fi
done
export LD_LIBRARY_PATH=$NV:$LD_LIBRARY_PATH

if [ -n "$ONCE" ]; then
    python -u scripts/live_worker.py --once $ONCE --max-seconds ${SECS:-15}
else
    python -u scripts/live_worker.py --hours 8.8
fi
rm -rf $NV
