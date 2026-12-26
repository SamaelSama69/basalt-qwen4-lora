#!/usr/bin/env bash
# start-8990-batch.sh MODE SLOTS KV SPEC - Phase 5 batch-LoRA gate launches (box)
# e.g. ./start-8990-batch.sh spec8 4 int8 8   |   ./start-8990-batch.sh turns 4 k8v4 0
# Env overrides: BASALT_PORT (default 8990 - use 8991 beside a running prod 8990) and
# EXTRA_ARGS (word-split, appended last - e.g. the item-1 disk pass:
#   BASALT_PORT=8991 EXTRA_ARGS="--conversation-cache-dir /tmp/item1-disk-store --conversation-cache-disk-mib 2048 --conversation-cache-disk-min-tokens 0" ./start-8990-batch.sh disk 4 int8 0)
set -euo pipefail
# bin/basalt lives at the repo root; these launch scripts are tracked in deploy/ (one level
# down) and also run from a root-level copy - resolve whichever directory holds the binary.
HERE="$(cd "$(dirname "$0")" && pwd)"
[ -x "$HERE/bin/basalt" ] || HERE="$(dirname "$HERE")"
cd "$HERE"
MODE="${1:-spec0}"; SLOTS="${2:-4}"; KV="${3:-int8}"; SPEC="${4:-0}"
PORT="${BASALT_PORT:-8990}"
# Machine-specific paths (override via env; defaults target the reference box).
PACK="${BASALT_PACK:-/home/server/Documents/Sham/basalt/models/Qwen4-35B-A3B-NVFP4.basalt}"
ADAPTERS="${LORA_ADAPTERS:-/home/server/Documents/Sham/basalt-lora-adapters}"
LOG=/tmp/merged-batch-$MODE.log
FREE_MIB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)
if [ "$FREE_MIB" -lt 16000 ]; then
    echo "REFUSING: only ${FREE_MIB} MiB VRAM free (need ~16000)" >&2
    exit 1
fi
nohup bin/basalt serve "$PACK" \
    --alias Qwen4-35B-A3B-AWQ-W4A16 \
    --host 0.0.0.0 --port "$PORT" \
    --max-running "$SLOTS" --max-context 262144 \
    --kv "$KV" --spec "$SPEC" \
    --lora-root "$ADAPTERS" \
    --lora-vram-mib 48 \
    --ple-io direct --ram-reserve-mib 4096 \
    --vision dynamic --gpu 0 \
    ${EXTRA_ARGS:-} \
    > "$LOG" 2>&1 &
echo "started pid=$! mode=$MODE slots=$SLOTS kv=$KV spec=$SPEC port=$PORT extra=${EXTRA_ARGS:-} log=$LOG"
