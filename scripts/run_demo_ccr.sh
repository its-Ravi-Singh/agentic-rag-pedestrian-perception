#!/bin/bash
#SBATCH --job-name=apr_demo
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.out
# pass your group with sbatch --account=<group> if ccr asks for it

# demo videos: runs the agent on a few test videos and draws what it did
# needs cache_ft and results_ft from run_agent_ft_ccr.sh, no gpu needed

set -e
cd $SLURM_SUBMIT_DIR
source venv/bin/activate
export PYTHONPATH=$PWD/src
export HF_HUB_OFFLINE=1

VIDEOS=${VIDEOS:-0339,0093,0299,0333,0244,0125,0336,0213}
python -u scripts/demo_video.py --videos $VIDEOS --thr 0.3 --tau 0.6 --esc-k 0 --alpha 0.5 --out Generated_Data/demo
ls -la Generated_Data/demo
echo "all done"
