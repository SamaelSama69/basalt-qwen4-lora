#!/usr/bin/env bash
# item4_gate.sh - item-4 real-engine GPU gate battery (DFlash2 batch LoRA), run 1.
# Gates: G1 identity (drafted vs stock, batch-4, fixed placement) | G2 switch isolation (dirty-switched
# gen2 vs fresh-engine gen2, virgin slots) | G3 reuse+drafting (the item-3 cross-slot test with the
# drafter on) | G5 throughput (report-only, 4 and 8 slots) | G6 health (crash-class greps, IMA counts).
# G4 (keep_live batch semantics) is DEFERRED pending a user scope decision: verification needs BYIELD-
# batch-LoRA tooling; token correctness is verify-guaranteed either way (the failure mode is
# acceptance-only); the design's conservative fallback (exclude batch from keep_live) is the alternative.
# Methodology (item-3 lessons): fixed placement (--diag-fixed-experts + --reproducible on every gate
# engine), same-family comparisons, one engine at a time with a graceful stop + 5s gap, 8989 untouched.
# Vacuity guards (qa.md:70-71): the drafted start log must say "DFlash2 drafting on" (the narrowed
# guard let the spec through) and the request summaries must show nonzero draft offers.
set -u
REPO=/home/server/Documents/Sham/basalt-lora-merged
cd "$REPO" || exit 1
PY="$REPO/.venv/bin/python"
PACK="${BASALT_PACK:-/home/server/Documents/Sham/basalt/models/Qwen4-35B-A3B-NVFP4.basalt}"
GLOG=/tmp/item4-gate.log
: > "$GLOG"
R=/tmp/phase5-gate/results
mkdir -p "$R"
say() { echo "$@" | tee -a "$GLOG"; }
step() {
  local label="$1"; shift
  say ""
  say "===== $label ====="
  "$@" 2>&1 | tee -a "$GLOG"
  return "${PIPESTATUS[0]}"
}
stop_8990() {  # graceful TERM; frees VRAM for the next engine (item3_gate2 pattern)
  local P
  P=$(ss -ltnp 2>/dev/null | grep ":8990 " | grep -oP "pid=\K[0-9]+" | head -1)
  if [ -n "$P" ]; then
    say "8990 listener pid=$P - TERM"
    kill "$P" 2>/dev/null
    for i in $(seq 1 15); do kill -0 "$P" 2>/dev/null || break; sleep 1; done
    if kill -0 "$P" 2>/dev/null; then say "ignored TERM - KILL"; kill -9 "$P" 2>/dev/null; sleep 2; fi
    ss -ltn 2>/dev/null | grep -q ":8990 " && say "WARN: 8990 still bound" || say "8990 stopped, port free"
  else
    say "(no 8990 listener - already down)"
  fi
  sleep 5
}
wait_ready() {  # wait_ready <log> - weights-loaded marker + port bound + settle; NO chat probe (run-1 lesson)
  local blog="$1" i ready=0
  for i in $(seq 1 120); do
    sleep 2
    if grep -qE "weights.*loaded" "$blog" 2>/dev/null && ss -ltn 2>/dev/null | grep -q ":8990 "; then
      ready=1; say "8990 WEIGHTS-LOADED after ~$((i*2))s"; break
    fi
  done
  if [ "$ready" != 1 ]; then say "8990 NOT READY after 240s - log tail:"; tail -25 "$blog" 2>&1 | tee -a "$GLOG"; return 1; fi
  sleep 2
}
FIXED="--diag-fixed-experts --reproducible"
DRAFTED_EXTRA="--drafter dflash2 --prompt-cache 6 $FIXED"

say "ITEM-4 GATE BATTERY RUN 1 start $(date -u +%FT%TZ)"
say "card pre: $(nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader)"

# --- 1. stock batch-4 (spec 0): G1 reference + G5 4-slot stock burst
say ""
say "===== 1. stock4 engine (spec 0, fixed placement) ====="
EXTRA_ARGS="$FIXED" bash deploy/start-8990-batch.sh i4stock 4 int8 0 2>&1 | tee -a "$GLOG"
wait_ready /tmp/merged-batch-i4stock.log || { say "GATE_ABORT: stock4 not ready"; exit 1; }
step "1a. G1 stock identity_out" "$PY" deploy/item4_gate.py identity_out "$R/g1_stock.json"
step "1b. G5 burst stock4" "$PY" deploy/item4_gate.py burst 4 256
stop_8990

# --- 2. drafted batch-4: G1 comparison + vacuity guards + G5 + G2 phases 1-2
say ""
say "===== 2. drafted4 engine (dflash2 spec 8 prompt-cache 6, fixed placement) ====="
EXTRA_ARGS="$DRAFTED_EXTRA" bash deploy/start-8990-batch.sh i4drafted 4 int8 8 2>&1 | tee -a "$GLOG"
wait_ready /tmp/merged-batch-i4drafted.log || { say "GATE_ABORT: drafted4 not ready"; exit 1; }
BLOG=/tmp/merged-batch-i4drafted.log
# basalt::log writes to the engine's own log (its path is echoed on stdout at start), NOT to the launcher's
# stdout log - run 1's guards grepped the wrong file and reported false FAILs.  The engine log carries both
# the "DFlash2 drafting on" info line and the per-request "drafts accepted X of Y" summaries; the stdout
# log's s-lines carry acc=<pct>.  (Same-config runs append to one engine log, so a stale info line is
# possible - the acc= signal is per-run and independent.)
ELLOG=$(grep -oE "engine log: \S+" "$BLOG" | head -1 | awk '{print $3}')
say "engine log: ${ELLOG:-<not parsed>}"
if [ -n "$ELLOG" ] && grep -q "DFlash2 drafting on" "$ELLOG"; then
  say "VACUITY-GUARD 1 PASS: 'DFlash2 drafting on' in the engine log (the narrowed guard let the spec through)"
else
  say "VACUITY-GUARD 1 FAIL: no 'DFlash2 drafting on' - the guard did NOT let the spec through"
fi
step "2a. G1 drafted identity_out" "$PY" deploy/item4_gate.py identity_out "$R/g1_draft.json"
say "draft counters after identity_out (nonzero offers = the drafter fired):"
grep -oE "drafts accepted [0-9]+ of [0-9]+" "$ELLOG" 2>/dev/null | tail -8 | tee -a "$GLOG"
OFFERED=$(grep -oE "drafts accepted [0-9]+ of [1-9][0-9]*" "$ELLOG" 2>/dev/null | wc -l)
ACC=$(grep -oE "acc=[0-9]+%" "$BLOG" | grep -cvE "acc=0%" || true)
say "VACUITY-GUARD 2: requests with nonzero draft offers = $OFFERED; stdout s-lines with acc>0% = $ACC"
step "2b. G1 identity_cmp (stock vs drafted)" "$PY" deploy/item4_gate.py identity_cmp "$R/g1_stock.json" "$R/g1_draft.json"
step "2c. G5 burst drafted4" "$PY" deploy/item4_gate.py burst 4 256
step "2d. G2 gen1_dirty (4 concurrent keyed gen1 requests dirty every slot)" "$PY" deploy/item4_gate.py gen1_dirty
step "2e. G2 gen2_after (unload A, load B, 4 concurrent gen2 on recycled slots)" "$PY" deploy/item4_gate.py gen2_after
say "gen2 acceptance counters (sanity: offers nonzero, rate not collapsed):"
grep -oE "drafts accepted [0-9]+ of [0-9]+" "$BLOG" | tail -6 | tee -a "$GLOG"
stop_8990

# --- 3. drafted4 FRESH: G2 virgin-slot baseline
say ""
say "===== 3. drafted4 FRESH engine (gen2 virgin-slot baseline) ====="
EXTRA_ARGS="$DRAFTED_EXTRA" bash deploy/start-8990-batch.sh i4drafted2 4 int8 8 2>&1 | tee -a "$GLOG"
wait_ready /tmp/merged-batch-i4drafted2.log || { say "GATE_ABORT: drafted2 not ready"; exit 1; }
step "3a. G2 gen2_fresh" "$PY" deploy/item4_gate.py gen2_fresh
step "3b. G2 g2_cmp (dirty-switched vs fresh)" "$PY" deploy/item4_gate.py g2_cmp "$R/g2_after.json" "$R/g2_fresh.json"
stop_8990

# --- 4. G3: the item-3 cross-slot test with the drafter on (standalone: own pipe-protocol engine)
say ""
say "===== 4. G3 cross_slot_lora_test.py with --drafter dflash2 --spec 8 (standalone) ====="
cd "$REPO/tests/program" || exit 1
step "4. G3 cross_slot drafted" "$PY" cross_slot_lora_test.py "$REPO/bin/basalt" "$PACK" --drafter dflash2 --spec 8
CS_RC=$?
cd "$REPO" || exit 1
say "cross_slot rc=$CS_RC"

# --- 5. G5: 8-slot throughput (report-only)
say ""
say "===== 5. G5 8-slot throughput (stock8, drafted8) ====="
EXTRA_ARGS="$FIXED" bash deploy/start-8990-batch.sh i4stock8 8 int8 0 2>&1 | tee -a "$GLOG"
wait_ready /tmp/merged-batch-i4stock8.log || { say "GATE_ABORT: stock8 not ready"; exit 1; }
step "5a. burst stock8" "$PY" deploy/item4_gate.py burst 8 256
stop_8990
EXTRA_ARGS="$DRAFTED_EXTRA" bash deploy/start-8990-batch.sh i4drafted8 8 int8 8 2>&1 | tee -a "$GLOG"
wait_ready /tmp/merged-batch-i4drafted8.log || { say "GATE_ABORT: drafted8 not ready"; exit 1; }
ELLOG8=$(grep -oE "engine log: \S+" /tmp/merged-batch-i4drafted8.log | head -1 | awk '{print $3}')
if [ -n "$ELLOG8" ] && grep -q "DFlash2 drafting on" "$ELLOG8"; then
  say "VACUITY-GUARD(8) PASS: drafting on"
else
  say "VACUITY-GUARD(8) FAIL"
fi
step "5b. burst drafted8" "$PY" deploy/item4_gate.py burst 8 256
stop_8990

# --- 6. G6: health greps over every gate log
say ""
say "===== 6. G6 health (crash-class greps + IMA counts) ====="
for L in /tmp/merged-batch-i4*.log; do
  CRASH=$(grep -inE "Traceback|Segmentation|SIGSEGV|SIGABRT|core dumped|CUDA error|CUDA failure|out of memory|assertion failed|internal error|panic|invalid argument" "$L" 2>/dev/null)
  if [ -z "$CRASH" ]; then say "crash-grep $(basename "$L"): EMPTY (good)"; else say "crash-grep $(basename "$L") MATCHES (inspect!):"; echo "$CRASH" | tee -a "$GLOG"; fi
  say "IMA word-count $(basename "$L"): $(grep -icw 'IMA' "$L" 2>/dev/null || true)"
done

# --- summary
say ""
say "===== ITEM-4 GATE RUN 1 SUMMARY ====="
say "G1 identity (drafted vs stock): $(grep -oE 'IDENTITY (PASS|FAIL)' "$GLOG" | tail -1)"
say "G2 switch isolation: $(grep -oE 'G2 (PASS|FAIL)' "$GLOG" | tail -1)"
say "G3 cross_slot drafted: rc=$CS_RC $(grep 'Cross-slot prefix reuse' "$GLOG" | tail -1)"
say "G5 bursts (report-only):"
grep -E "^BURST" "$GLOG" | tee -a "$GLOG"
say "G4 keep_live: DEFERRED (user scope decision pending)"
say "vacuity guards: $(grep -cE 'VACUITY-GUARD' "$GLOG") lines (FAILs flagged above)"
say "card final: $(nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader)"
say "full log: $GLOG"
say "ITEM-4 GATE RUN 1 done $(date -u +%FT%TZ)"