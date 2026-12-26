#!/usr/bin/env bash
# start-8990-batch.sh MODE SLOTS KV SPEC - Phase 5 batch-LoRA gate launches (box, port 8990)
# e.g. ./start-8990-batch.sh spec8 4 int8 8   |   ./start-8990-batch.sh turns 4 k8v4 0
set -euo pipefail
cd "$(dirname "$0")"
MODE="${1:-spec0}"; SLOTS="${2:-4}"; KV="${3:-int8}"; SPEC="${4:-0}"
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
    --host 0.0.0.0 --port 8990 \
    --max-running "$SLOTS" --max-context 262144 \
    --kv "$KV" --spec "$SPEC" \
    --lora-root "$ADAPTERS" \
    --lora-vram-mib 48 \
    --ple-io direct --ram-reserve-mib 4096 \
    --vision dynamic --gpu 0 \
    > "$LOG" 2>&1 &
echo "started pid=$! mode=$MODE slots=$SLOTS kv=$KV spec=$SPEC log=$LOG"
