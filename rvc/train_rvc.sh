#!/usr/bin/env bash
# Step 2: train an RVC voice model with Applio on a 6 GB card, exporting a small model at every save.
# Usage: APPLIO=~/Applio ./train_rvc.sh <model-name> <dataset-folder-of-wavs> [epochs=200]
#
# Settings that worked on a GTX 1060 6 GB with ~21 min of speech: 40 kHz, HiFi-GAN, batch 6, expandable_segments,
# pretrained on, ~2.9 min/epoch. Epoch 200 sounded most like me (15 "getting closer", 50 "closer", 180 ok, 200 best).
# Pitfall: Applio's preview inference at each save can run out of memory on 6 GB and kill training; if it does,
# wrap that call in rvc/train/train.py in a try/except for torch.cuda.OutOfMemoryError (I did, keeping train.py.orig).
# Check the flags against `python core.py <cmd> --help` for your Applio version.
set -eu
NAME=$1; DATA=$2; EPOCHS=${3:-200}
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$APPLIO"
PY=.venv/bin/python
$PY core.py preprocess --model-name "$NAME" --dataset-path "$DATA" --sample-rate 40000 --cpu-cores 4 --cut-preprocess Automatic
$PY core.py extract --model-name "$NAME" --sample-rate 40000 --f0-method rmvpe --embedder-model contentvec --gpu 0
# NOTE: --save-every-weights is NOT passed on purpose (passing it turns it off); the watcher below exports instead.
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY core.py train --model-name "$NAME" --vocoder HiFi-GAN \
  --sample-rate 40000 --batch-size 6 --total-epoch "$EPOCHS" --save-every-epoch 5 --save-only-latest --gpu 0 \
  --pretrained --index-algorithm Auto > "logs/$NAME.train.log" 2>&1 &
TP=$!
last=0
while kill -0 $TP 2>/dev/null; do          # export a small model every time the checkpoint is rewritten
  sleep 30
  m=$(stat -c %Y "logs/$NAME/G_2333333.pth" 2>/dev/null || echo 0)
  if [ "$m" != "$last" ] && [ "$m" != 0 ]; then
    sleep 45; last=$(stat -c %Y "logs/$NAME/G_2333333.pth")
    CUDA_VISIBLE_DEVICES= nice $PY "$HERE/extract_epoch.py" "$NAME" || true
  fi
done
$PY core.py index --model-name "$NAME" --index-algorithm Auto
ls -la "logs/$NAME"/*.pth "logs/$NAME"/*.index
