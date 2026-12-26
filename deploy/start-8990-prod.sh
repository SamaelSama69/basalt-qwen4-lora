#!/usr/bin/env bash
# start-8990-prod.sh - Phase 6 production batch-LoRA engine on port 8990 (box 192.168.10.3)
# User decisions 2026-12-26: 64 slots, no api-key (LAN-only), kv int8.
# Spec: was auto-off (Phase 5); FLIPPED to --drafter dflash2 --spec 8 by user decision later the
# same day ("flip it and test again") after the speed test showed 8989's default drafting at
# 1.74x prod spec-0 (589.6 vs 338.7 t/s single-stream) and item-4 made DFlash2 batch-LoRA
# capable.  The explicit --prompt-cache 6 is the warm-drafter gate's requirement
# (program/cli/arguments.cpp:383-390: a named drafter AND an explicit prompt-cache).
# Context: 262144/slot originally; raised to the pack's native 1048576 by user decision later the
# same day ("give 8990 the full context") - BASALT_CTX overrides.  The KV system is elastic: the
# per-slot cap is logical, total allocation stays bounded by free VRAM (the elastic ceiling).
# PREREQ: ~16 GiB free VRAM; 8989 (official Basalt) and 8999 (pipecat) must stay untouched.
set -euo pipefail
# bin/basalt lives at the repo root; these launch scripts are tracked in deploy/ (one level
# down) and also run from a root-level copy - resolve whichever directory holds the binary.
HERE="$(cd "$(dirname "$0")" && pwd)"
[ -x "$HERE/bin/basalt" ] || HERE="$(dirname "$HERE")"
cd "$HERE"
SLOTS="${1:-64}"
KV="${2:-int8}"
LOG=/tmp/merged-prod.log
# Machine-specific paths (override via env; defaults target the reference box).
PACK="${BASALT_PACK:-/home/server/Documents/Sham/basalt/models/Qwen4-35B-A3B-NVFP4.basalt}"
ADAPTERS="${LORA_ADAPTERS:-/home/server/Documents/Sham/basalt-lora-adapters}"
# Tuning 2026-12-26: RAM conversation-cache tier ON (default 0 = off). A parked conversation restores
# across turns AND slots (the tier is content-keyed, generation-filtered), which is what kills the
# full-context re-read (pp=.../0c) on huge OpenCode sessions. ~13 KB/token int8 -> a 200k-token park
# is ~2.6 GB; 12 GiB holds several, box has ~41 GiB RAM available. Disk tier stays off until the
# item-1 disk pass gates it. Activation rides the crash-fix binary (see README tuning plan).
CACHE_MIB="${CONVERSATION_CACHE_MIB:-12288}"
CTX="${BASALT_CTX:-1048576}"
FREE_MIB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)
if [ "$FREE_MIB" -lt 16000 ]; then
    echo "REFUSING: only ${FREE_MIB} MiB VRAM free (need ~16000)" >&2
    exit 1
fi
nohup bin/basalt serve "$PACK" \
    --alias Qwen4-35B-A3B-AWQ-W4A16 \
    --host 0.0.0.0 --port 8990 \
    --max-running "$SLOTS" --max-context "$CTX" \
    --kv "$KV" --spec 8 --drafter dflash2 --prompt-cache 6 \
    --lora-root "$ADAPTERS" \
    --lora-vram-mib 48 \
    --ple-io direct --ram-reserve-mib 4096 \
    --checkpoint-pool-mib 8192 \
    --conversation-cache-mib "$CACHE_MIB" \
    --vision dynamic --gpu 0 \
    > "$LOG" 2>&1 &
echo "started pid=$! slots=$SLOTS kv=$KV log=$LOG"
echo "wait for: ss -tnlp | grep 8990   then: tail -f $LOG"
echo "NOTE: 0.0.0.0 with no --api-key = open to the network (user decision: LAN-only until decided otherwise)."
