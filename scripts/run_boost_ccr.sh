#!/bin/bash
#SBATCH --job-name=apr_boost
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.out
# pass your group with sbatch --account=<group> if ccr asks for it

# cpu only: memory + motion + small mix on top of the saved adapter outputs in cache_ft

set -e
cd $SLURM_SUBMIT_DIR
source venv/bin/activate
export PYTHONPATH=$PWD/src
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# probe outputs (clip / dinov2) are used if the probe job made them
# pie is added as an extra test set if the pie job made its cache, nothing is fitted on pie
EXTRA=""
# the probe outputs for pie are the last thing the pie job writes, so the cache is complete by then
# NO_EXTRA=1 gives a jaad only run
if [ -f Generated_Data/results_probe/probe_pie_scene.npz ] && [ -z "$NO_EXTRA" ]; then
    EXTRA="--extra-cache Generated_Data/cache_pie --extra-ann Generated_Data/pie/pie_annotations.csv --extra-name pie"
fi
# outputs of the bigger models: frozen probes and the fine tuned large expert, if they exist
PROBE=""
for d in Generated_Data/results_probe Generated_Data/results_large; do
    if [ -d $d ]; then PROBE="$PROBE $d"; fi
done
if [ -n "$PROBE" ]; then PROBE="--probe $PROBE"; fi
python -u scripts/boost_from_cache.py --cache Generated_Data/cache_ft --results Generated_Data/results_ft \
    --out ${OUT:-Generated_Data/results_boost} $PROBE $EXTRA
echo "all done"
