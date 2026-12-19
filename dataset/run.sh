#!/usr/bin/env bash
# GOPT training data for Vietnamese learners, from donated recordings. See dataset/README.md.
#
#   dataset/run.sh export                    1. donated recordings -> $WORK/manifest.jsonl (clean, label-ready)
#   dataset/run.sh label --triage            2a. quick keep / drop sort on http://localhost:8770
#   dataset/run.sh cleanup [--apply]         2b. delete recordings we'll never use (dry run unless --apply)
#   dataset/run.sh label                     2c. labelling page on http://localhost:8770
#   dataset/run.sh build [options]           3. labels -> data/seq_data_vn/ for ./run_train.sh
#                                               options: --with-so762 --vn-repeat 2 --final --name vn
#   dataset/run.sh test                      unit tests (no models, no real data)
#   dataset/run.sh rebuild                   rebuild the tools image (after the speech image changes)
#
# Env: DYGO_DATASET_DIR (default ~/dygo-datasets/vn; keep it outside git and iCloud),
#      ENV_PROFILE (env-profiles/<name>.env holding VOICE_DONATION_KEY, default prod), PORT (default 8770).
set -euo pipefail  # (empty lists are written ${x[@]+"${x[@]}"}: macOS bash 3.2 treats them as unset)
HERE=$(cd "$(dirname "$0")" && pwd)
GOPT=$(dirname "$HERE")
ENGLISH=${ENGLISH_DIR:-$(cd "$GOPT/.." && pwd)/com.dygoacademy.english}
WORK=${DYGO_DATASET_DIR:-$HOME/dygo-datasets/vn}
PROJECT=${COMPOSE_PROJECT:-comdygoacademyenglish}
NETWORK=${DYGO_NETWORK:-${PROJECT}_dygo-network}
BASE=${IMAGE:-${PROJECT}-speech}
IMG=dygo-gopt-dataset
CMD=${1:-help}
shift || true

# KEY=value from a dotenv file, without running it as a script.
from_env_file() { [ -f "$1" ] && grep -E "^$2=" "$1" | tail -1 | cut -d= -f2- | sed -e 's/^"//' -e 's/"$//' || true; }

ensure_image() {
  if [ "$CMD" = rebuild ] || ! docker image inspect "$IMG" >/dev/null 2>&1; then
    docker image inspect "$BASE" >/dev/null 2>&1 || { echo "speech image $BASE not found: run 'docker compose build speech' in $ENGLISH first"; exit 1; }
    docker build -q -t "$IMG" --build-arg BASE="$BASE" "$HERE" >/dev/null
    echo "built $IMG"
  fi
}

run() {  # run <extra docker args...> -- <command...>
  local args=()
  while [ "$1" != "--" ]; do args+=("$1"); shift; done; shift
  mkdir -p "$WORK"
  chmod 700 "$WORK"
  docker run --rm -i ${args[@]+"${args[@]}"} \
    -v "$GOPT":/gopt -v "$ENGLISH/docker/speech/app":/srv/app:ro -v "$WORK":/work \
    -e SPEECH_APP=/srv -e GOPT_DIR=/gopt -w /gopt/dataset --entrypoint "$1" "$IMG" ${2+"${@:2}"}
}

# Keys for the bucket and the database, from the app's env files.
storage_env() {
  VOICE_DONATION_KEY=${VOICE_DONATION_KEY:-$(from_env_file "$ENGLISH/env-profiles/${ENV_PROFILE:-prod}.env" VOICE_DONATION_KEY)}
    [ -n "$VOICE_DONATION_KEY" ] || { echo "VOICE_DONATION_KEY not found in env-profiles/${ENV_PROFILE:-prod}.env"; exit 1; }
    PG=${POSTGRES_PASSWORD:-$(from_env_file "$ENGLISH/.env" POSTGRES_PASSWORD)}
    export VOICE_DONATION_KEY
    export STORAGE_ACCESS_KEY=${RUSTFS_ACCESS_KEY:-$(from_env_file "$ENGLISH/.env" RUSTFS_ACCESS_KEY)}
    export STORAGE_SECRET_KEY=${RUSTFS_SECRET_KEY:-$(from_env_file "$ENGLISH/.env" RUSTFS_SECRET_KEY)}
    export STORAGE_ACCESS_KEY=${STORAGE_ACCESS_KEY:-rustfsadmin} STORAGE_SECRET_KEY=${STORAGE_SECRET_KEY:-rustfsadmin}
    export DATABASE_ADMIN_URL=${DATABASE_ADMIN_URL:-postgresql://postgres:${PG:-postgres_password_local_dev}@supabase-db:5432/postgres}
}

# Secrets go in by name (-e VAR), so they never show in `ps` or shell history.
STORAGE_ARGS=(-e VOICE_DONATION_KEY -e STORAGE_ACCESS_KEY -e STORAGE_SECRET_KEY -e DATABASE_ADMIN_URL)

case "$CMD" in
  export)
    ensure_image
    storage_env
    run --network "$NETWORK" "${STORAGE_ARGS[@]}" \
      -e STORAGE_ENDPOINT="${STORAGE_ENDPOINT:-http://rustfs:9000}" -e VOICE_DONATION_BUCKET="${VOICE_DONATION_BUCKET:-voice-donations}" \
      -- python export_donations.py --work /work ${1+"$@"}
    echo "dataset folder: $WORK"
    ;;
  cleanup)
    ensure_image
    storage_env
    run --network "$NETWORK" "${STORAGE_ARGS[@]}" \
      -e STORAGE_ENDPOINT="${STORAGE_ENDPOINT:-http://rustfs:9000}" -e VOICE_DONATION_BUCKET="${VOICE_DONATION_BUCKET:-voice-donations}" \
      -- python cleanup_donations.py --work /work ${1+"$@"}
    ;;
  label)
    ensure_image
    echo "Open http://localhost:${PORT:-8770}  (Ctrl+C to stop; everything is saved as you go)"
    run -p "127.0.0.1:${PORT:-8770}:8770" -- python label_server.py --work /work --host 0.0.0.0 --port 8770 ${1+"$@"}
    ;;
  build)
    ensure_image
    run --cpus 3 --memory 4g -v "${PROJECT}_speech_models":/models -e HF_HOME=/models/hf -e MODEL_THREADS=3 \
      -- python build_gopt_data.py --work /work ${1+"$@"}
    ;;
  test)
    ensure_image
    run -- python -m pytest -q test_common.py
    ;;
  rebuild)
    ensure_image
    ;;
  *)
    sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
    ;;
esac
