#!/usr/bin/env bash
# start-8991.sh - the second adapter port ("something C": port-per-adapter, ONE engine instance).
# 8991 serves lora=qwen4-opencode-b; 8990 keeps serving qwen4-opencode.  Both ride the single
# engine on 8990 - concurrent use time-slices the one selected generation (drained switches).
# Manual launch (no supervisor - the basalt-qwen4.service unit is disabled by user decision).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
[ -f "$HERE/adapter_port_proxy.py" ] || HERE="$(dirname "$HERE")/deploy"
LISTEN="${1:-8991}"
TARGET="${2:-http://127.0.0.1:8990}"
ADAPTER="${3:-qwen4-opencode-b}"
LOG=/tmp/adapter-port-proxy.log
ss -ltn 2>/dev/null | grep -q ":$LISTEN " && { echo "port $LISTEN already bound"; exit 1; }
nohup python3 "$HERE/adapter_port_proxy.py" "$LISTEN" "$TARGET" "$ADAPTER" >> "$LOG" 2>&1 &
echo "started pid=$! port=$LISTEN -> $TARGET lora=$ADAPTER log=$LOG"