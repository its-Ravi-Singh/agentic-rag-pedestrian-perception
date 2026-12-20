#!/bin/bash
#SBATCH --job-name=apr_pie
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x_%j.out
# pass your group with sbatch --account=<group> if ccr asks for it

# pie test set (set03) with the jaad models, nothing is trained on pie
# videos and crops stay on the node's own disk, only the small cache files go to home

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
SETS=${SETS:-set03}

python -u scripts/pie_extract.py --sets $SETS --out $TMP/pie_crops --ctx $TMP/pie_crops_ctx --workers 6
cp $TMP/pie_crops/test_peds.csv $TMP/pie_crops/test_frames.csv Generated_Data/pie/

# same adapters as jaad, only the crop folders point to the pie crops
python - <<EOF
import yaml
cfg = yaml.safe_load(open("configs/adapters_ft.yaml"))
for n in cfg["crops"]:
    cfg["crops"][n] = "$TMP/pie_crops_ctx" if "ctx" in cfg["crops"][n] else "$TMP/pie_crops"
yaml.safe_dump(cfg, open("configs/adapters_ft_pie.yaml", "w"))
EOF

python -u scripts/cache_from_crops.py --config adapters_ft_pie.yaml --splits test --density-tool --data $TMP/pie_crops --out Generated_Data/cache_pie
python -u scripts/probe_backbones.py --apply-data $TMP/pie_crops --apply-ctx $TMP/pie_crops_ctx --apply-name pie --workers 10

rm -rf $NV
echo "all done"
