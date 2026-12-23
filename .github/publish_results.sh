#!/usr/bin/env bash
# Evaluate the trained generator, then commit the model and results to main.
set -euo pipefail

rm -rf models results
mkdir -p models results/progress
cp checkpoints/generator_ema.pt models/
cp outputs/training_losses.png outputs/training_log.json results/
python evaluate.py --real data/landscapes --fid-images 10000

# Keep six evenly spaced sample grids as a record of progress
python - <<'PY'
import shutil
from pathlib import Path
files = sorted(Path('outputs').glob('samples_epoch_*.png'))
for i in sorted({round(k * (len(files) - 1) / 5) for k in range(6)}):
    shutil.copy(files[i], 'results/progress')
PY

mv models results /tmp/
git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
git fetch origin main
git checkout -f -B publish origin/main
rm -rf models results
mv /tmp/models /tmp/results .
git add -A models results
git commit -m "Add trained model and results"
git push origin publish:main
