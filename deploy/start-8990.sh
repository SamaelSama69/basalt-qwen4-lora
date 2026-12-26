#!/usr/bin/env bash
# start-8990.sh - merged-engine LoRA server on port 8990 (box 192.168.10.3)
# Usage: ./start-8990.sh spec0|spec8   (from /home/server/Documents/Sham/basalt-lora-merged)
# spec0 = Phase 4 like-for-like vs the 139.8 tok/s baseline; spec8 = vs 257.3 tok/s.
# PREREQ: ~15 GiB free VRAM and a QUIET GPU (valid tok/s needs no co-tenant load).
set -euo pipefail
# bin/basalt lives at the repo root; these launch scripts are tracked in deploy/ (one level
# down) and also run from a root-level copy - resolve whichever directory holds the binary.
HERE="$(cd "$(dirname "$0")" && pwd)"
[ -x "$HERE/bin/basalt" ] || HERE="$(dirname "$HERE")"
cd "$HERE"
MODE="${1:-spec0}"
# Machine-specific paths (override via env; defaults target the reference box).
PACK="${BASALT_PACK:-/home/server/Documents/Sham/basalt/models/Qwen4-35B-A3B-NVFP4.basalt}"
ADAPTERS="${LORA_ADAPTERS:-/home/server/Documents/Sham/basalt-lora-adapters}"
LOG=/tmp/merged-$MODE.log

# resource guard: refuse to start without ~16 GiB free VRAM
FREE_MIB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)
if [ "$FREE_MIB" -lt 16000 ]; then
    echo "REFUSING: only ${FREE_MIB} MiB VRAM free (need ~16000); GPU busy or co-tenant loaded" >&2
    exit 1
fi

EXTRA=()
if [ "$MODE" = "spec8" ]; then
    EXTRA=(--drafter dflash2 --spec 8 --prompt-cache 6)
else
    EXTRA=(--spec 0)
fi

# solo LoRA (Phase 4/5 era): --max-running 1. Phase 5 (feat/batch-lora) lifts this to 64.
nohup bin/basalt serve "$PACK" \
    --alias Qwen4-35B-A3B-AWQ-W4A16 \
    --host 0.0.0.0 --port 8990 \
    --max-running 1 --max-context 262144 \
    --kv int8 \
    "${EXTRA[@]}" \
    --lora-root "$ADAPTERS" \
    --lora-vram-mib 48 \
    --ple-io direct --ram-reserve-mib 4096 \
    --vision dynamic --gpu 0 \
    > "$LOG" 2>&1 &
echo "started pid=$! mode=$MODE log=$LOG"
echo "wait for: ss -tnlp | grep 8990   then: tail -f $LOG"
echo "NOTE: 0.0.0.0 with no --api-key = open to the network (LAN-only until decided otherwise)."