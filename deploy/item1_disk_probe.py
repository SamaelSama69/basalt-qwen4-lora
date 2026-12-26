#!/usr/bin/env python3
"""item-1 disk-cache real-engine probe (gate engine on BASALT_BASE, default :8991).

A companion to batch_lora_gate.py (same deploy/ directory); it imports that module for the
HTTP helpers. Validates the generation-tagged disk conversation cache end-to-end: the spill
on idle-park, the read-back after a restart, the generation filter (a different generation's
records are never restored), and erase_generation on unload.

Launch the engine with the disk tier on, e.g. (from the repo root):
  BASALT_PORT=8991 EXTRA_ARGS="--conversation-cache-dir /tmp/item1-disk-store \
--conversation-cache-disk-mib 2048 --conversation-cache-disk-min-tokens 0" \
  deploy/start-8990-batch.sh disk 4 int8 0

Phases (run one at a time; the orchestrator interleaves engine restarts + log/store-dir
checks between them):
  a  load gen1, a two-turn indigo conversation, then WAIT OUT the idle-park grace
     (kParkAfterBusy = 15 s, state.hpp:667) so gen1 parks -> flows to the disk tier (parks
     auto). The orchestrator then gracefully stops the engine and checks the store dir holds
     gen1's record. WITHOUT the wait a lone conversation on free slots stays in its active
     slot and is never spilled (the exit-spill only flushes parked / cached conversations).
  b  (after a restart with the SAME store) load gen1, replay both turns -> expect
     "conversation cache: read ... tokens from disk" lines and disk_restored > 0.
  c  load gen2, run the SAME conversation text under gen2 (must NOT restore gen1's record:
     cold, cached_tokens 0), then switch back to gen1 (its record must be warm again -
     RAM/disk, generation-filtered to gen1 by disk.best's request_lora_generation).
  d  unload gen1 -> erase_generation reclaims gen1's records (the store dir shrinks); gen2
     must still serve afterwards.

All chat calls are temperature 0. Prints status/X-LoRA-Generation/usage/content per call.
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)   # batch_lora_gate.py lives beside this probe in deploy/
os.environ.setdefault("BASALT_BASE", "http://127.0.0.1:8991/v1")
import batch_lora_gate as g  # noqa: E402

# A conversation must sit idle for kParkAfterBusy (state.hpp:667) before the engine parks it.
# Phase a waits past that (with margin) so gen1 reaches the disk tier before the graceful stop.
PARK_GRACE_S = 15
IDLE_WAIT_S = 20

M1 = [{"role": "user", "content": "My favourite colour is indigo. Reply with exactly: noted"}]


def turn2(ans):
    return M1 + [{"role": "assistant", "content": ans or ""},
                 {"role": "user", "content": "What is my favourite colour? Reply briefly."}]


def run(msgs, lora, tag, max_tokens=32):
    st, hd, r = g.chat("", lora=lora, max_tokens=max_tokens, messages=msgs)
    s = g.summ(st, hd, r)
    print(f"{tag}: status={s['status']} gen={s['x_lora_generation']} usage={s['usage']} "
          f"content={s['content']!r}", flush=True)
    return s


def load(name, tag):
    st, hd, resp = g.load_adapter(name)
    print(f"{tag}: status={st} body={resp}", flush=True)
    return resp.get("generation")


phase = sys.argv[1] if len(sys.argv) > 1 else ""
if phase == "a":
    load(g.ADAPTER, "LOAD-A")
    st, hd, r1 = g.chat("", lora=g.ADAPTER, max_tokens=16, messages=M1)
    s1 = g.summ(st, hd, r1)
    print(f"GEN1-T1: status={s1['status']} gen={s1['x_lora_generation']} usage={s1['usage']} "
          f"content={s1['content']!r}", flush=True)
    run(turn2(s1["content"]), g.ADAPTER, "GEN1-T2")
    # Hold the conversation idle past kParkAfterBusy so the engine parks gen1 -> the disk tier.
    # A lone conversation on free slots otherwise stays active and the exit-spill skips it.
    print(f"PHASE-A-IDLE-WAIT sleeping {IDLE_WAIT_S}s (>= kParkAfterBusy {PARK_GRACE_S}s) "
          f"so gen1 parks -> disk", flush=True)
    time.sleep(IDLE_WAIT_S)
    print("PHASE-A-HTTP-DONE (orchestrator: graceful stop; check the store dir holds gen1's record)",
          flush=True)
elif phase == "b":
    load(g.ADAPTER, "LOAD-A-RESTART")
    st, hd, r1 = g.chat("", lora=g.ADAPTER, max_tokens=16, messages=M1)
    s1 = g.summ(st, hd, r1)
    print(f"GEN1-T1-REPLAY: status={s1['status']} gen={s1['x_lora_generation']} usage={s1['usage']} "
          f"content={s1['content']!r}", flush=True)
    run(turn2(s1["content"]), g.ADAPTER, "GEN1-T2-REPLAY")
    print("PHASE-B-HTTP-DONE (orchestrator: grep the read-back lines for both replays)", flush=True)
elif phase == "c":
    load(g.ADAPTER_B, "LOAD-B")
    st, hd, r1 = g.chat("", lora=g.ADAPTER_B, max_tokens=16, messages=M1)
    s1 = g.summ(st, hd, r1)
    print(f"GEN2-T1: status={s1['status']} gen={s1['x_lora_generation']} usage={s1['usage']} "
          f"content={s1['content']!r}", flush=True)
    run(turn2(s1["content"]), g.ADAPTER_B, "GEN2-T2")
    # back to gen1 (still loaded): its record must be warm again (RAM/disk, generation-filtered to gen1)
    st, hd, r1 = g.chat("", lora=g.ADAPTER, max_tokens=16, messages=M1)
    s1b = g.summ(st, hd, r1)
    print(f"GEN1-T1-AGAIN: status={s1b['status']} gen={s1b['x_lora_generation']} usage={s1b['usage']} "
          f"content={s1b['content']!r}", flush=True)
    run(turn2(s1b["content"]), g.ADAPTER, "GEN1-T2-AGAIN")
    print("PHASE-C-HTTP-DONE (orchestrator: gen2 segment must show NO disk read-back; gen1-again must)",
          flush=True)
elif phase == "d":
    st, hd, resp = g.unload_adapter(g.ADAPTER)
    print(f"UNLOAD-A: status={st} body={resp}", flush=True)
    run(M1, g.ADAPTER_B, "GEN2-AFTER-UNLOAD-A")
    print("PHASE-D-HTTP-DONE (orchestrator: store-dir shrink check - erase_generation reclaimed gen1)",
          flush=True)
else:
    print(__doc__)
    sys.exit(2)