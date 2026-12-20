#!/bin/bash
#SBATCH --job-name=apr_pie_large
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --gres=gpu:1
#SBATCH --constraint="V100|A100|H100"
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# pass your group with sbatch --account=<group> if ccr asks for it

# runs the fine tuned large models (trained on jaad only) on the pie test crops
# the crops are cut again on the node's disk, same videos and boxes so the rows match the pie cache

set -e
cd $SLURM_SUBMIT_DIR
source venv/bin/activate
export PYTHONPATH=$PWD/src
export HF_HUB_OFFLINE=1

NV=/tmp/nvlib_$SLURM_JOB_ID
mkdir -p $NV
for f in /usr/lib/x86_64-linux-gnu/libcuda.so* /usr/lib/x86_64-linux-gnu/libnvidia-ml.so* /usr/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so* /usr/lib/x86_64-linux-gnu/libnvidia-nvvm.so*; do
    if [ -e "$f" ]; then ln -sf $f $NV/; fi
done
export LD_LIBRARY_PATH=$NV:$LD_LIBRARY_PATH

TMP=${SLURMTMPDIR:-/tmp/pie_$SLURM_JOB_ID}
mkdir -p $TMP
python -u scripts/pie_extract.py --sets set03 --out $TMP/pie_crops --ctx $TMP/pie_crops_ctx --workers 6
# rows must line up with the first pie run
cmp $TMP/pie_crops/test_peds.csv Generated_Data/pie/test_peds.csv
cmp $TMP/pie_crops/test_frames.csv Generated_Data/pie/test_frames.csv

for B in dino clip; do
    for ATTR in action look cross occlusion weather road_presence; do
        if [ -f Generated_Data/results_large/ft${B}_$ATTR.pt ]; then
            python -u scripts/finetune_large.py --attr $ATTR --backbone $B --workers 10 \
                --apply-data $TMP/pie_crops --apply-ctx $TMP/pie_crops_ctx --apply-name pie
        fi
    done
done

rm -rf $NV
echo "all done"
