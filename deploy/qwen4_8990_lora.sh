#!/usr/bin/env bash
# qwen4_8990_lora.sh — launch/manage the Basalt Qwen4 two-port LoRA stack.
#
# Topology (ONE engine instance):
#   engine : basalt serve.server front on 127.0.0.1:8970 (loopback only), which
#            spawns bin/basalt --serve as its child. Owns the OpenAI routes and
#            runtime LoRA (--lora-root).
#   gate   : qwen4-two-port-gate.service (systemd --user) fronting
#            :8990 = LoRA port (injects "lora": "qwen4-opencode" by default)
#            :8989 = base port (strips any "lora" key; keyless = generation 0)
#
# The ENGINE HAS NO AUTOSTART UNIT by design: it comes up only when this script
# runs `start` (or `foreground`). The gate unit is enabled in systemd and may
# already be listening (returning 502 upstream while the engine is down);
# `start` ensures it, `stop` stops it via systemctl.
#
# Speed flags (the Dec-26 throughput sweep's optimum, unchanged since):
#   --spec 8 --drafter dflash2 --prompt-cache 6   (drafting = 1.74x vs spec 0)
#   --kv int8                                     (best draft acceptance of the KV shapes swept)
#   --max-running 64 --max-context 1048576        (64 slots, full native context)
#   --lora-vram-mib 48 --ple-io ram --ram-reserve-mib 4096
#   --checkpoint-pool-mib 8192 --conversation-cache-mib 12288
#   --vision dynamic --gpu 0
#
# Usage:
#   ./qwen4_8990_lora.sh            start engine + gate, register qwen4-opencode
#   ./qwen4_8990_lora.sh stop       stop gate + engine
#   ./qwen4_8990_lora.sh status     engine / gate / adapter state
#   ./qwen4_8990_lora.sh foreground engine in this terminal (gate must already run)
set -euo pipefail

BASALT_DIR=/home/server/Documents/Sham/basalt-lora-merged
GATE_SCRIPT=/home/server/Documents/Sham/qwen4_two_port_gate.py
GATE_UNIT=qwen4-two-port-gate.service
MODEL=/home/server/Documents/Sham/basalt/models/Qwen4-35B-A3B-NVFP4.basalt
ALIAS=Qwen4-35B-A3B-AWQ-W4A16
LORA_ROOT=/home/server/Documents/Sham/basalt-lora-adapters
LORA_KEY=qwen4-opencode

ENGINE_HOST=127.0.0.1
ENGINE_PORT=8970
GATE_LORA_PORT=8990
GATE_BASE_PORT=8989
ENGINE_LOG=/tmp/basalt-8970.log

cd "$BASALT_DIR"

ENGINE_ARGS=(
  --engine-bin "$BASALT_DIR/bin/basalt"
  --model "$MODEL" --alias "$ALIAS"
  --host "$ENGINE_HOST" --port "$ENGINE_PORT"
  --max-running 64 --max-context 1048576 --kv int8
  --spec 8 --drafter dflash2 --prompt-cache 6
  --lora-root "$LORA_ROOT" --lora-vram-mib 48
  --ple-io ram --ram-reserve-mib 4096 --checkpoint-pool-mib 8192
  --conversation-cache-mib 12288
  --vision dynamic --gpu 0
)

port_pid() {  # $1 = port; prints the listening pid or nothing
  ss -ltnp 2>/dev/null | grep -aE "[:.]$1 " | sed -n 's/.*pid=\([0-9]*\).*/\1/p' | head -n1
}

start_engine() {
  local pid free_mib
  pid="$(port_pid "$ENGINE_PORT" || true)"
  if [ -n "$pid" ]; then
    echo "engine :$ENGINE_PORT already running (pid $pid)"
    return 0
  fi
  free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 2>/dev/null || echo 0)"
  if [ "$free_mib" -lt 16000 ]; then
    echo "WARNING: only ${free_mib} MiB VRAM free (engine wants ~16000) - attempting start anyway" >&2
  fi
  echo "starting engine on $ENGINE_HOST:$ENGINE_PORT (log: $ENGINE_LOG) ..."
  : > "$ENGINE_LOG"
  setsid nohup .venv/bin/python -m serve.server "${ENGINE_ARGS[@]}" \
    > "$ENGINE_LOG" 2>&1 < /dev/null &
  for _ in $(seq 1 300); do
    if grep -aq 'weights  loaded' "$ENGINE_LOG" 2>/dev/null; then
      echo "engine ready: weights loaded on :$ENGINE_PORT"
      return 0
    fi
    sleep 1
  done
  echo "engine not ready after 300s - check $ENGINE_LOG" >&2
  return 1
}

start_gate() {
  local lpid bpid
  lpid="$(port_pid "$GATE_LORA_PORT" || true)"
  bpid="$(port_pid "$GATE_BASE_PORT" || true)"
  if [ -n "$lpid" ] && [ "$lpid" = "$bpid" ]; then
    echo "gate already running (pid $lpid)"
    return 0
  fi
  if systemctl --user cat "$GATE_UNIT" >/dev/null 2>&1; then
    systemctl --user start "$GATE_UNIT"
    echo "gate started via systemd --user ($GATE_UNIT)"
  else
    echo "unit $GATE_UNIT missing - running gate detached"
    GATE_UPSTREAM="http://127.0.0.1:$ENGINE_PORT" \
    GATE_LORA_PORT="$GATE_LORA_PORT" GATE_BASE_PORT="$GATE_BASE_PORT" \
    GATE_LORA_KEY="$LORA_KEY" GATE_LOG=/tmp/qwen4-gen-gate.log \
    setsid nohup /usr/bin/python3 "$GATE_SCRIPT" \
      > /tmp/qwen4-gen-gate.log 2>&1 < /dev/null &
  fi
  for _ in $(seq 1 30); do
    if [ -n "$(port_pid "$GATE_LORA_PORT" || true)" ] && [ -n "$(port_pid "$GATE_BASE_PORT" || true)" ]; then
      echo "gate listening: :$GATE_LORA_PORT (LoRA) + :$GATE_BASE_PORT (base)"
      return 0
    fi
    sleep 1
  done
  echo "gate not listening after 30s" >&2
  return 1
}

register_lora() {
  local adapters code
  adapters="$(curl -s --max-time 5 "http://127.0.0.1:$ENGINE_PORT/v1/lora_adapters" 2>/dev/null || true)"
  if printf '%s' "$adapters" | grep -aq "\"$LORA_KEY\""; then
    echo "lora adapter already registered: $LORA_KEY"
    return 0
  fi
  echo "registering lora adapter $LORA_KEY ..."
  for _ in $(seq 1 60); do
    code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 \
      -X POST "http://127.0.0.1:$ENGINE_PORT/v1/load_lora_adapter" \
      -H 'Content-Type: application/json' \
      -d "{\"lora_name\":\"$LORA_KEY\"}" 2>/dev/null || true)"
    if [ "$code" = "200" ]; then
      echo "lora adapter registered: $LORA_KEY"
      return 0
    fi
    sleep 2  # 409 = engine busy (weights loading / request in flight), retry
  done
  echo "warning: could not register $LORA_KEY (last HTTP $code)" >&2
  return 1
}

stop_engine() {
  local epid cpid
  epid="$(port_pid "$ENGINE_PORT" || true)"
  # model-specific: with the ThinkingCap engine (qwen4_thinkingcap_8998.sh)
  # running, a bare "bin/basalt --serve" pgrep could match the wrong child.
  cpid="$(pgrep -f "bin/basalt --serv[e].*models/Qwen4-35B-A3B-NVFP4" | head -n1 || true)"
  [ -n "$epid" ] && kill "$epid" 2>/dev/null || true
  [ -n "$cpid" ] && kill "$cpid" 2>/dev/null || true
  for _ in $(seq 1 15); do
    sleep 1
    [ -z "$(port_pid "$ENGINE_PORT" || true)" ] && break
  done
  [ -n "$epid" ] && kill -9 "$epid" 2>/dev/null || true
  [ -n "$cpid" ] && kill -9 "$cpid" 2>/dev/null || true
  echo "engine stopped"
}

stop_all() {
  if systemctl --user cat "$GATE_UNIT" >/dev/null 2>&1; then
    systemctl --user stop "$GATE_UNIT" 2>/dev/null || true
    echo "gate stopped via systemd --user ($GATE_UNIT)"
  fi
  local gpid
  gpid="$(port_pid "$GATE_LORA_PORT" || true)"
  if [ -n "$gpid" ]; then kill "$gpid" 2>/dev/null || true; echo "gate stopped (pid $gpid)"; fi
  stop_engine
}

status_all() {
  local epid lpid bpid adapters rc=0
  epid="$(port_pid "$ENGINE_PORT" || true)"
  lpid="$(port_pid "$GATE_LORA_PORT" || true)"
  bpid="$(port_pid "$GATE_BASE_PORT" || true)"
  if [ -n "$epid" ]; then echo "engine  :$ENGINE_PORT UP (pid $epid)"; else echo "engine  :$ENGINE_PORT DOWN"; rc=1; fi
  if [ -n "$lpid" ] && [ -n "$bpid" ]; then
    echo "gate    :$GATE_LORA_PORT (LoRA) + :$GATE_BASE_PORT (base) UP (pid $lpid)"
  else
    echo "gate    DOWN"; rc=1
  fi
  adapters="$(curl -s --max-time 3 "http://127.0.0.1:$ENGINE_PORT/v1/lora_adapters" 2>/dev/null || true)"
  if printf '%s' "$adapters" | grep -aq "\"$LORA_KEY\""; then
    echo "adapter $LORA_KEY registered"
  else
    echo "adapter $LORA_KEY NOT registered"; rc=1
  fi
  return $rc
}

cmd="${1:-start}"
case "$cmd" in
  start)
    start_engine
    start_gate
    register_lora
    echo "done: http://192.168.10.3:$GATE_LORA_PORT/v1 (LoRA)  http://192.168.10.3:$GATE_BASE_PORT/v1 (base)"
    ;;
  stop)
    stop_all
    ;;
  status)
    status_all
    ;;
  foreground)
    echo "running engine in foreground on :$ENGINE_PORT (gate must already run)"
    exec .venv/bin/python -m serve.server "${ENGINE_ARGS[@]}"
    ;;
  *)
    echo "usage: $0 [start|stop|status|foreground]" >&2
    exit 2
    ;;
esac
