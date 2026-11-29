#!/bin/bash
#SBATCH --job-name=sam3_pc59
#SBATCH --output=logs/sam3_pc59_%j.out
#SBATCH --error=logs/sam3_pc59_%j.err
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=72:00:00
#SBATCH --gres=gpu:2g.35gb:1

# Job 2 of Method A (PASCAL-Context 59): A2 then A1, run_finetune_pc59.py, same paths.yaml as the main job
# (needs pc59_root; out_root = the main job's out_root, outputs go to <out_root>/pc59/).
# Estimate: about 25-45 h (to the 4-epoch cap; early stopping usually ends sooner). Killed / time limit?
# sbatch this file again: finished steps are skipped and a model in training resumes from its checkpoint.
# Send back: the whole folder outputs/pc59/send_back_pc59/ + the folders outputs/pc59/*/*_val_conf/.
set -euo pipefail

export TMPDIR=/datastore/dungmt/tmp
mkdir -p "$TMPDIR" logs

cd /datastore/dungmt/Fine_tuning_sam3
source /datastore/dungmt/venv_sam3/bin/activate

nvidia-smi
df -h /datastore/dungmt
mkdir -p outputs/pc59
dd if=/dev/zero of=outputs/pc59/_write_test bs=1M count=1024 conv=fsync
rm outputs/pc59/_write_test
echo "WRITE TEST OK"

python -u run_finetune_pc59.py --config paths.yaml
