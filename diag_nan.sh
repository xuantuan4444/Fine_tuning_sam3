#!/bin/bash
#SBATCH --job-name=sam3_diag
#SBATCH --output=logs/sam3_diag_%j.out
#SBATCH --error=logs/sam3_diag_%j.err
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:2g.35gb:1

# Diagnostic run (28/11, ft_diag_nan.py): ~200 steps of VOC A2, City A2 and ~100 of VOC A1, ~30-40 min.
# Writes only outputs_diag_nan/ (reads outputs/data_coco). Send back the whole outputs_diag_nan/ folder.
set -euo pipefail

export TMPDIR=/datastore/dungmt/tmp
mkdir -p "$TMPDIR" logs

cd /datastore/dungmt/Fine_tuning_sam3
source /datastore/dungmt/venv_sam3/bin/activate

nvidia-smi
df -h /datastore/dungmt
dd if=/dev/zero of=outputs/_write_test bs=1M count=1024 conv=fsync
rm outputs/_write_test
echo "WRITE TEST OK"

python -u ft_diag_nan.py --config paths.yaml
