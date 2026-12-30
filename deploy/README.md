# deploy/ — reference batch-LoRA engine launch + real-engine gate

Operational artifacts for running and verifying the merged Basalt engine with runtime
LoRA in batch mode (`--max-running > 1`, single active adapter generation). These were
the working scripts used to bring the Phase 5 gate up on the reference box; they are
versioned here so the deployment and the gate are reproducible.

Nothing here is imported by the engine — these are standalone shell/Python scripts.

## Launch scripts

All three launch `bin/basalt serve` (the project test port **8990**; the official
Basalt stays on 8989, untouched — `start-8990-batch.sh` can move to another port with
`BASALT_PORT` so a gate can run beside a live prod 8990). Each refuses to start unless
~16 GiB of VRAM is free, and runs the engine in the background writing to `/tmp/merged-*.log`.

| script | purpose | knobs |
|---|---|---|
| `start-8990.sh` | **solo** LoRA (`--max-running 1`), Phase 4/5 era | `spec0` \| `spec8` (spec8 = `--drafter dflash2 --spec 8 --prompt-cache 6`) |
| `start-8990-batch.sh` | **batch** gate launches (multi-slot LoRA) | `MODE SLOTS KV SPEC`, e.g. `spec8 4 int8 8` or `turns 4 k8v4 0`; env `BASALT_PORT`, `EXTRA_ARGS` |
| `start-8990-prod.sh` | **production** profile: 64 slots, checkpoint pool 8192 MiB | `SLOTS KV`, e.g. `64 int8` |

In batch mode with runtime LoRA the engine auto-disables speculative decoding (policy 2);
`start-8990-prod.sh` passes `--spec 0` explicitly. Keyless text requests are refused while
an adapter generation is selected (policy 1) — every keyed request must carry the adapter.

## Gate client — `batch_lora_gate.py`

Stdlib-only real-engine batch-LoRA gate (no pytest/requests). Modes:

| mode | what it checks |
|---|---|
| `solo_ref OUT.json` | adapter pre-loaded; sequential keyed refs + keyless base -> a reference JSON |
| `batch_main [REF.json]` | in-batch sequential refs, then concurrent keyed requests; compares (token-exact), `X-LoRA-Generation` per reply, keyless-while-selected serves base |
| `busy_probe` | long gens in background; mid-batch load/unload must refuse busy; then drain |
| `switch_probe` | gen-1 two-turn conversation (warm), unload, keyless base, load gen-2, keyed gen-2 cold, stale key refused |
| `probe` | `GET /lora_adapters` + `/metrics` slot lines |

Run against a live engine, e.g.:

```sh
.venv/bin/python batch_lora_gate.py batch_main /path/to/solo_ref.json
```

## Disk-cache probe — `item1_disk_probe.py`

A companion to the gate client (same directory; it imports `batch_lora_gate` for the HTTP helpers). It validates the generation-tagged **disk** conversation cache end-to-end on a live engine: the spill on idle-park, the read-back after a restart, the generation filter (a different generation's records are never restored), and `erase_generation` on unload. Run one phase at a time (`a`/`b`/`c`/`d`); the orchestrator interleaves engine restarts and log/store-dir checks between them. Phase `a` waits out the idle-park grace (`kParkAfterBusy` = 15 s) so a lone conversation parks → disk before the graceful stop — an active, never-parked conversation is not spilled.

```sh
.venv/bin/python item1_disk_probe.py a   # then graceful-stop the engine; check the store dir
```

## Configuration (env overrides)

The scripts default to the reference box; override via environment to run elsewhere:

| variable | default | used by |
|---|---|---|
| `BASALT_PACK` | `/home/server/Documents/Sham/basalt/models/Qwen4-35B-A3B-NVFP4.basalt` | launch scripts |
| `LORA_ADAPTERS` | `/home/server/Documents/Sham/basalt-lora-adapters` | launch scripts |
| `BASALT_PORT` | `8990` | `start-8990-batch.sh` |
| `EXTRA_ARGS` | *(empty)* | `start-8990-batch.sh` — word-split, appended last (e.g. the item-1 disk-cache pass: `--conversation-cache-dir /tmp/item1-disk-store --conversation-cache-disk-mib 2048 --conversation-cache-disk-min-tokens 0`) |
| `BASALT_BASE` | `http://127.0.0.1:8990/v1` | gate client |
| `BASALT_MODEL` | `Qwen4-35B-A3B-AWQ-W4A16` | gate client |
| `LORA_ADAPTER` | `qwen4-opencode` | gate client |
| `LORA_ADAPTER_B` | `qwen4-opencode-b` | gate client |

## Prerequisites

- A built `bin/basalt` from the repo root. The launch scripts resolve it from their own location — the tracked scripts live in `deploy/` (so they look one level up to the repo root), while a root-level copy uses that copy's directory — so they run in place from `deploy/` or from a root copy alike.
- ~16 GiB free VRAM and a quiet GPU (valid throughput numbers need no co-tenant load).
- The adapter directory to contain the PEFT adapters named in `LORA_ADAPTER`/`LORA_ADAPTER_B`.