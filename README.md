# Basalt Qwen4 LoRA — runtime LoRA for Qwen4-35B-A3B on Blackwell

> **What this is:** a merge of the [ReGo2552/basalt-qwen4-lora](https://github.com/ReGo2552/basalt-qwen4-lora) runtime-PEFT-LoRA fork of [Basalt](https://github.com/jesdga95/basalt) with the **latest upstream Basalt** (post-v0.11.0), tuned for one specific production setup: a single-user [OpenCode](https://opencode.ai) coding agent on a local RTX PRO 6000 Blackwell, serving a Qwen4-35B-A3B NVFP4 pack with the Hugging Face **OpenCode harness LoRA adapter** hot-swappable at runtime.
>
> **Status:** ✅ merge with upstream HEAD **committed** (`merge/upstream-head`, 32/32 conflicts resolved, generation-keyed audit done) → Phase 4 validation gate on the merged build is next. See [Status board](#status-board) and [Test log](#test-log-living). This README is kept current with measured facts as work proceeds.

| | |
|---|---|
| **License** | MIT (upstream Basalt © 2026 Jesús Gulfo; LoRA fork © ReGo2552) |
| **Engine base** | Basalt `v0.7.3-471-g7e8de8d2` + LoRA stack (22 commits) — **merged with upstream `779aa53b6`** (post-v0.11.0) on branch `merge/upstream-head` |
| **Model** | Qwen4-35B-A3B, NVFP4 `.basalt` pack (format v2, ~33 GiB) |
| **Adapter** | [`harness-hub/Qwen4-35B-A3B-opencode-adapted`](https://huggingface.co/harness-hub/Qwen4-35B-A3B-opencode-adapted) (Apache-2.0) |
| **Target GPU** | NVIDIA RTX PRO 6000 Blackwell Workstation (sm_120, 97,887 MiB) |
| **Last updated** | 2026-12-24 (merge committed ✅ + call-site audit done ✅ — Phase 4 validation next) |

---

## Provenance & attribution

| Layer | Source | License |
|---|---|---|
| Inference engine | [jesdga95/basalt](https://github.com/jesdga95/basalt) — local engine for NVIDIA Blackwell | MIT, © 2026 Jesús Gulfo |
| Runtime LoRA + prefix caching | [ReGo2552/basalt-qwen4-lora](https://github.com/ReGo2552/basalt-qwen4-lora) (fork of Basalt `7e8de8d`) | MIT |
| This merge & tuning | Sham Solanki, Dec 2026 | MIT |
| LoRA adapter weights | [harness-hub/Qwen4-35B-A3B-opencode-adapted](https://huggingface.co/harness-hub/Qwen4-35B-A3B-opencode-adapted) | Apache-2.0 |
| Model pack | Qwen4-35B-A3B NVFP4 Basalt pack | per Qwen/Upstream terms |

The fork's original README is preserved as [`README-fork.md`](README-fork.md).

## Why this fork exists

Official Basalt has **no LoRA support**: feature request [jesdga95/basalt#418](https://github.com/jesdga95/basalt/issues/418) is open, and both candidate PRs were closed unmerged — [#1897](https://github.com/jesdga95/basalt/pull/1897) (runtime `--lora`, closed Dec 20 2026: conflicts + quiet) and [#1481](https://github.com/jesdga95/basalt/pull/1481) (merge-at-load, closed Dec 19 2026: CI build failures + missing KLD validation). The ReGo2552 fork adds hot-swappable runtime PEFT LoRA for exactly this model family; this repo rebases that capability onto the **latest** engine so we keep both LoRA and current upstream fixes/perf work.

## Hardware & software environment (confirmed)

Measured on the deployment box, 2026-12-23:

| Component | Value |
|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 97,887 MiB (sm_120) |
| Driver | 610.43.02 |
| CUDA toolkit | 13.1 (`/usr/local/cuda-13.1`; fork release CI pins 13.0.2 — 13.1 satisfies "or newer") |
| CPU | AMD Ryzen Threadripper PRO 9995WX (96 cores / 192 threads) |
| RAM | 125 GiB (134,290,944,000 B) |
| OS | Ubuntu 24.04, kernel-reported GCC 13.3.0 |
| Build tools | cmake 4.5.1, ninja 1.13.2, uv 0.14.0 (venv `~/.build-tools`), Python 3.12.3 |
| Disk | 1.8 TB NVMe, **37 GB free (98% used)** — build artifacts must stay lean |

## Model & adapter facts (confirmed)

**Pack:** `Qwen4-35B-A3B-NVFP4.basalt` — header magic `BASALTMF`, **format version 2**, ~33 GiB on disk, API alias `Qwen4-35B-A3B-AWQ-W4A16`, native context **1,048,576 tokens**. The fork's base engine reads version-2 packs (`kModelVersion = 2` at `7e8de8d`), so pack compatibility at the format level is confirmed; full-load validation is pending (see Test log).

**Reference numbers — official Basalt v0.10.0 serving this same pack on this same box** (from `/metrics`, Dec 23 2026; kept here as the comparison baseline for the fork):

| Metric | Value |
|---|---|
| Best decode | **1,058.1 tok/s** (single request, 546 output tokens) |
| Best prefill | **44,296 tok/s** (20,456-token prompt read) |
| Elastic KV ceiling (with co-tenant load) | 2,673,492 tokens |
| KV format | int8; ~13 KB/token at the ceiling (~35 GB) |
| Expert cache | 17,282 MiB, 10,240 expert slots resident |
| Serving totals that day | 1,015 requests, 167.9 M prompt tokens, 161.6 M cache-reused |

**Adapter:** `harness-hub/Qwen4-35B-A3B-opencode-adapted` — PEFT LoRA, **r=32, alpha=64, dropout=0**, `target_modules = [q_proj, o_proj, k_proj, v_proj]` (the 10 full-attention layers; experts, linear-attention and vision tower were frozen during RL). `adapter_model.safetensors` = **27,537,056 B (~26.3 MiB)**. Verified to match the fork's supported QSA targets exactly.

HF-reported gains (evaluated under OpenCode 2.2.7, temp 1.0, 256K context, web tools off — cited, not yet re-measured here):

- SWE-bench Pro (hard): **24–34% fewer output tokens** per solved attempt (0.72×/0.66×/0.76× at low/high/xhigh); accuracy −2.6/−2.6/+1.3 pts vs base.
- Terminal-Bench 2.1: **30–45% fewer output tokens** (0.55×/0.58×/0.70×); −3.0/−1.4/+2.4 pts.
- 9–15% fewer tool calls per solved attempt.

## Merge status (living section)

| Fact | Value |
|---|---|
| Fork base (merge-base with upstream) | `7e8de8d` = `v0.7.3-471-g7e8de8d2` |
| Fork-specific commits | **22** (several wide: 50 files/+1427, 43/+1915, 27/+958, 28/+713, 7/+4309) |
| Upstream target | re-pinned HEAD **`779aa53b6`** (post-**v0.11.0**; target moved f236ba1d → 779aa53b6 during refetch, +6 commits) — user decision 2026-12-23: absolute latest |
| Upstream delta from fork base | **1,477 commits** (749 to v0.10.0; 728 from v0.10.0 to HEAD) |
| Files changed by fork | 137 |
| Files changed by upstream (to v0.10.0 / HEAD) | 1,276 / — |
| **Overlap (conflict surface)** | **88 files** vs HEAD (73 vs v0.10.0) — core `qwen4exp` decode/prefill/verify/kernels/load + serve handlers |
| Strategy | single `git merge --no-ff --no-commit 779aa53b6` into the fork on `merge/upstream-head`; resolve the overlaps once (preferred over rebasing 22 wide commits) |
| **Merge result** | ✅ **commit `eba30336a`** (2026-12-24): 32 conflicts resolved — upstream = new base structure, fork LoRA hooks re-applied as additive instrumentation; README keep-ours; ci.yml union; rollback tag `pre-merge-baseline` at `ce3a5acd3` |
| **Post-merge audit** | ✅ generation-keyed call sites (`best`/`covers_park`/`drop_superseded`/`erase_generation`) verified on the merged tree; one leak found + fixed (`session_request_read.cpp held_tokens()` — `best()` now keyed by request generation, disk tier gated like restore()) |
| Validation | ⏳ Phase 4 gate pending: merged SOLO build on box, ctest LoRA suite, serve tests, QA-doc procedures, load/unload/reload cycle, greedy_identity --slots, spec-0 + spec-8 like-for-like |

## Status board

- [x] **Phase 0 — research & clone:** delta, overlap, pack-format compat, adapter verification, license check
- [x] **GitHub baseline:** public repo created, fork `main` pushed
- [x] **Phase 2a — baseline build:** 500/500 targets; `bin/basalt` (226 MB) + `basalt-vision`/`bench`/`device`; `.venv` via uv (9 packages)
- [x] **Phase 2b — baseline validation:** pack load ✅ → adapter register ✅ → per-request `"lora"` inference ✅ → reasoning ✅ → tool calls ✅ → speed measured (Test log)
- [x] **Phase 3 — merge** `upstream/main` (re-pinned `779aa53b6`) into fork: commit `eba30336a` on `merge/upstream-head`; 32/32 conflicts resolved per reviewed plan (spec-reviewer rounds 1–2); generation-keyed call-site audit done (1 leak fixed)
- [ ] **Phase 3b — Batch-LoRA enablement (NEW, user requirement "max running 64 + fix this lora limitation"):** audit fork's LoRA hooks for batch-row coverage → single-active-generation batch design (all requests share `qwen4-opencode`; mixed adapters refuse/serialize) → relax Python/C++ solo gates → drafter interaction → parity + new batch-correctness tests. Fallbacks: solo-LoRA + batch-non-LoRA hybrid, or solo-only documented. *(Runs after the Phase 4 gate — sequencing is blocking.)*
- [ ] **Phase 4 — rebuild merged engine** + re-validate (pack, adapter, inference, perf vs v0.10.0 reference above; spec-0 vs 139.8, spec-8 vs 257.3 attribution baselines)
- [ ] **Phase 5 — use-case wiring:** port 8990 alongside official Basalt 8989, OpenCode provider config, launch script
- [ ] **Phase 6 — docs & review:** README kept current, architecture review, final summary

## Building from source

```bash
# tools (once): cmake >= 3.30, ninja, uv, gcc >= 13, CUDA >= 13.0 toolkit
git clone https://github.com/SamaelSama69/basalt-qwen4-lora.git
cd basalt-qwen4-lora

export PATH="$HOME/.build-tools/bin:$PATH"        # cmake / ninja / uv
export CUDA_HOME=/usr/local/cuda-13.1

cmake --preset release \
  -DBASALT_MODELS=qwen4exp \
  -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DBUILD_TESTING=OFF \
  -DBASALT_UV="$HOME/.build-tools/bin/uv" \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc

cmake --build build -j 8      # -j caps RAM: each nvcc/g++ compile can take ~1 GB
```

Outputs: `bin/basalt` (engine) and `.venv` (Python server env via `uv sync --locked --inexact`). Configure on the deployment box took 2.5 s; the qwen4exp-only build is **500 ninja targets**.

## Running with the LoRA adapter

```bash
# adapters live in subfolders of --lora-root (adapter_config.json + adapter_model.safetensors)
bin/basalt serve /path/to/Qwen4-35B-A3B-NVFP4.basalt \
  --alias Qwen4-35B-A3B-AWQ-W4A16 \
  --host 0.0.0.0 --port 8990 \
  --max-running 1 --max-context 262144 \
  --kv int8 \
  --drafter dflash2 --spec 8 --prompt-cache 6 \
  --lora-root /path/to/adapters-root \
  --lora-vram-mib 32 \
  --vision dynamic --gpu 0
```

Register the adapter once the server is ready (idle):

```bash
curl -fsS http://127.0.0.1:8990/v1/load_lora_adapter \
  -H 'Content-Type: application/json' \
  -d '{"lora_name":"qwen4-opencode"}'
```

Select it per request (requests **without** `"lora"` run the base model):

```bash
curl -fsS http://127.0.0.1:8990/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-AWQ-W4A16","lora":"qwen4-opencode",
       "messages":[{"role":"user","content":"Reply with OK only"}]}'
```

**OpenCode wiring** (V2 config — the model `body` injects the per-request `lora` key):

```jsonc
"qwen4-lora": {
  "name": "Qwen 4 + OpenCode harness LoRA (Basalt fork, :8990)",
  "package": "aisdk:@ai-sdk/openai-compatible",
  "settings": { "baseURL": "http://192.168.10.3:8990/v1", "apiKey": "not-needed" },
  "models": {
    "Qwen4-35B-A3B-AWQ-W4A16": {
      "name": "Qwen4 35B A3B + harness LoRA",
      "modelID": "Qwen4-35B-A3B-AWQ-W4A16",
      "body": { "lora": "qwen4-opencode" },
      "limit": { "context": 262144, "output": 16384 },
      "capabilities": { "tools": true, "input": ["text", "image"], "output": ["text"] },
      "compatibility": { "reasoningField": "reasoning_content" }
    }
  }
}
```

### Hard constraints of the fork's LoRA mode (from `data/flags.toml` + fork README)

- **`--max-running 1`** — one active text request; others queue. ⚠️ **User requirement: up to 64 concurrent with the adapter** — this is the fork's design limit (solo session only; batch slots carry no generation). Phase 3b (Batch-LoRA enablement) is scoped to lift it via a single-active-generation batch design; until that lands, 64 slots + LoRA are mutually exclusive. (The official engine runs 32 slots but has no LoRA at all.)
- Disk conversation cache is **off** in LoRA mode; in-memory prefixes are isolated per adapter load ("generation"), so switching base↔adapter never reuses another generation's KV.
- Prefix reuse with speculation requires `--drafter mtp|dflash2` **and** explicit `--prompt-cache N > 0`; `--spec 0/1` gives direct (non-reusing) mode.
- Standard PEFT LoRA only: no DoRA, rsLoRA, adapter bias, vision targets, or `lm_head`.
- Single GPU, expert pool enabled (no `--no-pool`), uniform NVFP4/MXFP8 experts.
- `--lora-vram-mib` (1–105, default 105) reserves VRAM for non-routed FP32 factors **before** expert-cache sizing; oversized adapters fail to register.

## Test log (living — appended as runs happen)

### 2026-12-23 — environment & artifact verification
- Pack header verified on box: magic `BASALTMF`, **version 2**, 33 GiB → readable by fork base engine (format-level).
- Adapter downloaded & config verified: PEFT LORA, r=32, α=64, dropout 0, targets `[q_proj, o_proj, k_proj, v_proj]`, base `Qwen/Qwen4-35B-A3B`, CAUSAL_LM. Files: `adapter_config.json` (1,149 B), `adapter_model.safetensors` (27,537,056 B).
- Fork cloned (blobless) to Windows workdir; delta analysis: 22 fork commits vs 1,477 upstream; 88-file overlap vs HEAD.
- CMake configure on box: **SUCCESS** — nvcc 13.1.115, GCC 13.3.0, CUDA arch 120, model `qwen4exp`, `.venv` via uv 0.14.0. Build: 500 targets, `-j 8` (RAM-capped).
- GitHub: public repo created, fork `main` pushed as version-control baseline.

### 2026-12-23 — baseline build & validation (fork as-is, BEFORE merge) — ALL PASS
Environment note: vLLM on 8998 had already stopped on its own; official Basalt 8989 was holding ~70 GB VRAM / 44 GB RAM (elastic KV grown from earlier 818K-token conversations). Fork launched **alongside** 8989 with a minimal footprint — no service disruption.

- **Build:** `[500/500]` targets, `-j 8`. Artifacts: `bin/basalt` 226,630,352 B; `.venv` synced via uv 0.14.0 (9 packages: jinja2, markupsafe, numpy 2.5.3, pillow, psutil, pypdf, pyyaml, regex, tqdm).
- **Launch (port 8990, alongside 8989):** `--max-running 1 --max-context 262144 --kv int8 --spec 0 --lora-root ... --lora-vram-mib 48 --ple-io direct --ram-reserve-mib 4096 --vision dynamic`
- **Pack load on fork base engine: SUCCESS** — v0.7.3-era engine reads the v0.10.0-era v2 NVFP4 pack. Placement: `cuda0 14.5 GiB + ram 5.1 GiB = 19.6 GiB loaded in 6.9 s`; 0 experts on SSD; KV elastic ceiling 262,144 (slots=1).
- **Adapter register:** `POST /v1/load_lora_adapter` → `{"lora_name":"qwen4-opencode","generation":1}`; `GET /v1/lora_adapters` lists it.
- **Per-request LoRA inference:** chat completion with `"lora":"qwen4-opencode"` → correct answer, **`X-LoRA-Generation: 1`** response header present.
- **Speed (300-token generation, `--spec 0`, experts split VRAM/RAM, n-gram on SSD):**

  | | decode tok/s | prefill tok/s |
  |---|---|---|
  | WITH LoRA | **139.8** | 359.7 |
  | BASE (no lora) | 133.8 | 257.6 |

  → **LoRA overhead ≈ 0** (within run-to-run noise). These are NON-speculative numbers; the official v0.10.0 reference (1,058 tok/s) uses DFlash2 `--spec 8`. Fork docs confirm drafter + `--prompt-cache N>0` work in LoRA mode — tuning step for post-merge.
- **Reasoning:** thinking enabled → `reasoning_content` present (67 chars), `reasoning_tokens: 51`, correct answer (391).
- **Tool calls:** `finish_reason: "tool_calls"`, correct function name + `{"city": "Mumbai"}` arguments.
- Server warns `no api key, open to the network` on 0.0.0.0:8990 — fine for LAN testing, matches 8989's current exposure; add `--api-key` before any wider exposure.

- **Pre-merge spec-8 measurement** (fork-main; recorded for post-merge attribution). Exact command for the like-for-like Phase 4 re-run:
  `bin/basalt serve <pack> --alias Qwen4-35B-A3B-AWQ-W4A16 --host 0.0.0.0 --port 8990 --max-running 1 --max-context 262144 --kv int8 --drafter dflash2 --spec 8 --prompt-cache 6 --lora-root /home/server/Documents/Sham/basalt-lora-adapters --lora-vram-mib 48 --ple-io direct --ram-reserve-mib 4096 --vision dynamic --gpu 0` (box env: CUDA 13.1, GCC 13.3; 8990 server PID 77348; same 300-token prompt):

  | | decode tok/s | prefill tok/s | drafts offered/accepted |
  |---|---|---|---|
  | WITH LoRA | **257.3** | 655.3 | 328/189 (57.6%) |
  | BASE | 264.2 | 610.5 | 317/184 (58.0%) |

  spec-8 ≈ 1.84–1.97× over spec-0; LoRA overhead under speculation ≈ 2.6%. Gap vs official v0.10.0 (1,058 tok/s) expected — fork base lacks 749+ upstream qwen4exp optimizations and serves n-gram from SSD (`--ple-io direct`). **257.3 is the Phase-4 attribution baseline.** (8990 server now runs this spec-8 config, PID 77348.)

### 2026-12-24 — merge with upstream HEAD: committed + audited
- **Merge executed** on `merge/upstream-head`: `git merge --no-ff --no-commit 779aa53b6` (merge-base `7e8de8d278...` verified; rerere on). **32 conflicts resolved** (1,926 files staged), committed as **`eba30336a`**; branch + rollback tag `pre-merge-baseline` pushed to GitHub.
- Resolution policy (reviewed plan v2): upstream = new base structure; fork's routed-LoRA hooks re-applied as additive instrumentation (pool_native.cpp 8 hooks; cache_size.cpp `lora_map` folded into upstream's late-bytes reserve + ram_reserve delta convention; memory_plan.cpp LoRA workspace block; qsa.cpp `adapt_qkv` on upstream's head-count norm_rope flow; gdn.cpp adapt branch inside upstream's tp_sync/defer_output flow). README keep-ours; ci.yml union; fork-only files keep fork's.
- Hardest overlap — `request_restore.cpp` (fork generation-isolated prefix caching vs upstream KV copy-on-write `bf6f4dfc` + admit_room restructure): fork's gates carried into upstream's `select_sources` — `best()` keyed by `request_lora_generation`, `same_generation` live-chain gate, `keep_live_draft` retention, generation-change clears the solo book, incoming `adapter_generation` checked before the disk read.
- **Mandatory post-merge audit** (bare `best(` / `covers_park` / `drop_superseded` / `erase_generation` on the merged tree): every in-memory site verified generation-keyed. **One leak found + fixed:** `session_request_read.cpp held_tokens()` called `best()` without the generation (the `= 0` default would count another generation's parked conversations) — now keyed by `request_lora_generation`, and its disk-tier read gated `!scoped` like `restore()` does. Bind order verified: the request generation is bound at parse time ("Bind before the first prompt operation"), before `held_tokens()` can run.
- Not yet done (Phase 4): merged build on box + full validation suite (ctest LoRA suite, serve tests, QA-doc procedures, load/unload/reload cycle, greedy_identity --slots, spec-0/spec-8 like-for-like). Merge watch item CLOSED: the KV-format switches (`KvSwitches`) are instantiated on the merged tree (upstream's own call in `plan_memory()`, plus load-time guards in `engine_run.cpp`) — the dropped fork block was a stale duplicate.

### Pending (to be filled in)
- [x] Baseline build completion + `bin/basalt` + `.venv` verification — DONE (above)
- [x] Fork engine loads the v2 NVFP4 pack — DONE (19.6 GiB, 6.9 s)
- [x] Adapter registers via `/v1/load_lora_adapter`; `X-LoRA-Generation` observed — DONE (gen 1)
- [x] Chat completion with `"lora":"qwen4-opencode"` returns sane output; reasoning/tool fields intact — DONE
- [x] Drafter-enabled speed run (`--drafter dflash2 --spec 8 --prompt-cache 6`) in LoRA mode — DONE pre-merge on fork-main (257.3 tok/s; attribution baseline)
- [ ] Context ceiling probe beyond 256K on fork base (1M is what official v0.10.0 does)
- [ ] Post-merge rebuild: same tests re-run on merged engine (upstream HEAD)
- [ ] OpenCode end-to-end session through the fork provider

## Repository layout

```
src/, include/        engine (basalt, basalt-bench, basalt-vision) — LoRA: src/models/qwen4exp/{lora,kernels}, decode/prefill hooks
serve/                Python server (OpenAI/Anthropic API, stats page) — LoRA: serve/lora.py
tools/                converter, .basalt reader, quality suite
tests/                parity/unit tests incl. QSA/routed/shared LoRA parity
README-fork.md        original ReGo2552 fork README (preserved)
```

## Links

- Upstream engine: https://github.com/jesdga95/basalt
- LoRA fork: https://github.com/ReGo2552/basalt-qwen4-lora
- Adapter: https://huggingface.co/harness-hub/Qwen4-35B-A3B-opencode-adapted
- HF harness-adapters blog: https://huggingface.co/blog/qwen4-harness-adapters
- Basalt LoRA feature request: https://github.com/jesdga95/basalt/issues/418
