#!/usr/bin/env bash
# Train GOPT on speechocean762 in a one-off CPU container (limited so it can't
# starve the UAT containers). Needs data/ filled from data.zip first.
#   ./run_train.sh [repeat-count]      (default 1; the paper averages 5)
# Env: AM (data/seq_data_<AM>, default librispeech), LR (default 1e-3), EPOCHS (default 100),
#      INIT (weights to fine-tune from, path relative to this folder), TAG (added to the exp name).
#   Fine-tune on Vietnamese data built by dataset/:  AM=vn LR=1e-4 INIT=exp/<run>/models/best_audio_model.pth ./run_train.sh 3
set -euo pipefail
cd "$(dirname "$0")"
AM=${AM:-librispeech}
[ -f "data/seq_data_${AM}/tr_feat.npy" ] || { echo "data/seq_data_${AM} is missing: unzip data.zip into data/ (see data/README.md), or build it with dataset/run.sh build"; exit 1; }
[ -z "${INIT:-}" ] || [ -f "$INIT" ] || { echo "INIT file not found: $INIT"; exit 1; }
REPEATS=${1:-1}
IMAGE=${IMAGE:-comdygoacademyenglish-speech}   # CPU torch + numpy, no new installs
docker run --rm --name dygo_gopt -e AM="$AM" -e LR="${LR:-1e-3}" -e EPOCHS="${EPOCHS:-100}" -e INIT="${INIT:-}" -e TAG="${TAG:-}" --cpus 3 --memory 4g -v "$PWD":/gopt -w /gopt/src --entrypoint bash "$IMAGE" -c '
  set -e
  lr=${LR:-1e-3}; depth=3; head=1; batch_size=25; embed_dim=24; model=gopt; am=${AM:-librispeech}
  init_arg=""; [ -z "$INIT" ] || init_arg="--init-model ../$INIT"
  exp_dir=../exp/gopt-${lr}-${depth}-${head}-${batch_size}-${embed_dim}-${model}-${am}${INIT:+-ft}${TAG:+-$TAG}-br
  for r in $(seq 0 $(('"$REPEATS"'-1))); do
    mkdir -p $exp_dir-$r
    python ./traintest.py --lr $lr --exp-dir $exp_dir-$r --goptdepth $depth --goptheads $head \
      --batch_size $batch_size --embed_dim $embed_dim --model $model --am $am --n-epochs ${EPOCHS:-100} $init_arg
  done
  python ./collect_summary.py --exp-dir $exp_dir || true
'
