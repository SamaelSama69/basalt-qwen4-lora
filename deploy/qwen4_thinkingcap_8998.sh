#!/usr/bin/env bash
# qwen4_thinkingcap_8998.sh — launch/manage the ThinkingCap Qwen4 engine (second instance).
#
# Topology (parallel to qwen4_8990_lora.sh, ONE engine instance, no gate):
#   engine : basalt serve.server front on 0.0.0.0:8998, which spawns
#            bin/basalt --serve as its child. Owns the OpenAI routes.
#            No gate, no LoRA root: pure ThinkingCap base serving.
#
# Model: ThinkingCap-Qwen4-35B-A3B-NVFP4.basalt - the token-efficient finetune
# of Qwen4-35B-A3B (-29% output tokens, 76.7% vs 77.9% base accuracy).
# Served under the SAME model name as the 8990 stack (alias
# Qwen4-35B-A3B-AWQ-W4A16) so the existing OpenCode qwen-blackwell entry
# (:8998) keeps working with an unchanged modelID.
#
# VRAM/sizing: matched to the 8990 stack's launcher (Dec 31: the 8990 engine
# is closed, so this instance no longer needs to coexist with it): 64 slots,
# elastic KV, --checkpoint-pool-mib 8192, --conversation-cache-mib 12288, and
# the model's default 544 MiB VRAM reserve (no --vram-reserve-mib). The expert
# cache stays profile-capped at 10240 slots either way. Parked conversations
# also spill to a 32 GiB SSD tier (--conversation-cache-disk-mib) that persists
# across restarts, so a long session restores from disk instead of re-reading.
# Speed flags match the proven set (dflash2/spec8/prompt-cache6, int8 KV).
#
# The engine has NO autostart unit by design (same rule as the 8990 stack):
# it comes up only when this script runs `start` (or `foreground`).
#
# Usage:
#   ./qwen4_thinkingcap_8998.sh            start engine
#   ./qwen4_thinkingcap_8998.sh stop       stop engine
#   ./qwen4_thinkingcap_8998.sh status     engine state
#   ./qwen4_thinkingcap_8998.sh foreground engine in this terminal
set -euo pipefail

BASALT_DIR=/home/server/Documents/Sham/basalt-lora-merged
MODEL=/home/server/Documents/Sham/basalt/models/ThinkingCap-Qwen4-35B-A3B-NVFP4.basalt
ALIAS=Qwen4-35B-A3B-AWQ-W4A16

ENGINE_HOST=0.0.0.0
ENGINE_PORT=8998
ENGINE_LOG=/tmp/basalt-8998.log

cd "$BASALT_DIR"

ENGINE_ARGS=(
  --engine-bin "$BASALT_DIR/bin/basalt"
  --model "$MODEL" --alias "$ALIAS"
  --host "$ENGINE_HOST" --port "$ENGINE_PORT"
  --max-running 64 --max-context 1048576 --kv int8
  --spec 8 --drafter dflash2 --prompt-cache 6
  --ple-io direct --ram-reserve-mib 4096 --checkpoint-pool-mib 8192
  --conversation-cache-mib 12288 --conversation-cache-disk-mib 32768
  --conversation-cache-dir /home/server/Documents/Sham/basalt-conversation-cache
  --vision dynamic --gpu 0
)

port_pid() {  # $1 = port; prints the listening pid or nothing
  ss -ltnp 2>/dev/null | grep -aE "[:.]$1 " | sed -n 's/.*pid=\([0-9]*\).*/\1/p' | head -n1
}

child_pid() {  # the ThinkingCap engine child only (never the 8990 stack's)
  pgrep -f "bin/basalt --serv[e].*models/ThinkingCap-Qwen4" | head -n1 || true
}

start_engine() {
  local pid free_mib
  pid="$(port_pid "$ENGINE_PORT" || true)"
  if [ -n "$pid" ]; then
    echo "engine :$ENGINE_PORT already running (pid $pid)"
    return 0
  fi
  free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 2>/dev/null || echo 0)"
  if [ "$free_mib" -lt 20000 ]; then
    echo "WARNING: only ${free_mib} MiB VRAM free (engine wants ~20000) - attempting start anyway" >&2
  fi
  echo "starting ThinkingCap engine on $ENGINE_HOST:$ENGINE_PORT (log: $ENGINE_LOG) ..."
  : > "$ENGINE_LOG"
  setsid nohup .venv/bin/python -m serve.server "${ENGINE_ARGS[@]}" \
    > "$ENGINE_LOG" 2>&1 < /dev/null &
  for _ in $(seq 1 420); do
    if grep -aq 'weights  loaded' "$ENGINE_LOG" 2>/dev/null; then
      echo "engine ready: ThinkingCap weights loaded on :$ENGINE_PORT"
      return 0
    fi
    sleep 1
  done
  echo "engine not ready after 420s - check $ENGINE_LOG" >&2
  return 1
}

stop_engine() {
  local epid cpid
  epid="$(port_pid "$ENGINE_PORT" || true)"
  cpid="$(child_pid || true)"
  [ -n "$epid" ] && kill "$epid" 2>/dev/null || true
  [ -n "$cpid" ] && kill "$cpid" 2>/dev/null || true
  for _ in $(seq 1 20); do
    sleep 1
    [ -z "$(port_pid "$ENGINE_PORT" || true)" ] && break
  done
  [ -n "$epid" ] && kill -9 "$epid" 2>/dev/null || true
  [ -n "$cpid" ] && kill -9 "$cpid" 2>/dev/null || true
  echo "ThinkingCap engine stopped"
}

status_all() {
  local epid rc=0
  epid="$(port_pid "$ENGINE_PORT" || true)"
  if [ -n "$epid" ]; then
    echo "ThinkingCap engine :$ENGINE_PORT UP (pid $epid)"
    curl -s --max-time 3 "http://127.0.0.1:$ENGINE_PORT/v1/models" 2>/dev/null | head -c 200 || true
    echo
  else
    echo "ThinkingCap engine :$ENGINE_PORT DOWN"
    rc=1
  fi
  return $rc
}

cmd="${1:-start}"
case "$cmd" in
  start)
    start_engine
    echo "done: http://192.168.10.3:$ENGINE_PORT/v1 (ThinkingCap, model $ALIAS)"
    ;;
  stop)
    stop_engine
    ;;
  status)
    status_all
    ;;
  foreground)
    echo "running ThinkingCap engine in foreground on :$ENGINE_PORT"
    exec .venv/bin/python -m serve.server "${ENGINE_ARGS[@]}"
    ;;
  *)
    echo "usage: $0 [start|stop|status|foreground]" >&2
    exit 2
    ;;
esac