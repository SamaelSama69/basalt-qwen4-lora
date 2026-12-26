# Basalt Qwen4 LoRA — runtime LoRA for Qwen4-35B-A3B on Blackwell

> **What this is:** a merge of the [ReGo2552/basalt-qwen4-lora](https://github.com/ReGo2552/basalt-qwen4-lora) runtime-PEFT-LoRA fork of [Basalt](https://github.com/jesdga95/basalt) with the **latest upstream Basalt** (post-v0.11.0), tuned for one specific production setup: a single-user [OpenCode](https://opencode.ai) coding agent on a local RTX PRO 6000 Blackwell, serving a Qwen4-35B-A3B NVFP4 pack with the Hugging Face **OpenCode harness LoRA adapter** hot-swappable at runtime.
>
> **Status:** ✅ **Batch-LoRA DONE** - Phase 5 real-engine gate ALL PASS (2a-2g, 2026-12-26; 3 live-found bugs fixed: PMATCH routing `8ffc93cda`, CLI `--lora-root` gate `b8ee7b809`, spec auto-off placement `650ac5221`); folded to `main` (user sign-off). **Phase 6 wiring DONE + E2E PASS**: 64-slot prod engine on :8990 (`start-8990-prod.sh`, checkpoint pool 8192 MiB), OpenCode provider `qwen-basalt-lora` with per-request `lora` body key, OpenCode -> engine round-trip verified 2026-12-26. See [Status board](#status-board) and [Test log](#test-log-living). This README is kept current with measured facts as work proceeds.

| | |
|---|---|
| **License** | MIT (upstream Basalt © 2026 Jesús Gulfo; LoRA fork © ReGo2552) |
| **Engine base** | Basalt `v0.7.3-471-g7e8de8d2` + LoRA stack (22 commits) — **merged with upstream `779aa53b6`** (post-v0.11.0) on branch `merge/upstream-head` |
| **Model** | Qwen4-35B-A3B, NVFP4 `.basalt` pack (format v2, ~33 GiB) |
| **Adapter** | [`harness-hub/Qwen4-35B-A3B-opencode-adapted`](https://huggingface.co/harness-hub/Qwen4-35B-A3B-opencode-adapted) (Apache-2.0) |
| **Target GPU** | NVIDIA RTX PRO 6000 Blackwell Workstation (sm_120, 97,887 MiB) |
| **Last updated** | 2026-12-26 (item-1 real-engine gate on 8991: battery partial PASS — 2a/2b/2d green, **2c found a deterministic engine crash, fix in progress**; gate-tool metrics-port bug fixed `3911bbdc2`) |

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
| **Fold** | ✅ Phase 4 fold: `main` = `32cddb88b` (2026-12-24, user sign-off after the Phase 4 gate). ✅ **Batch-LoRA fold: `main` = `650ac5221`** (fast-forward from `feat/batch-lora`, 2026-12-26, user sign-off after the Phase 5 real-engine gate); `feat/batch-lora` kept at the same commit, `pre-merge-baseline` tag untouched as rollback |
| **Post-merge audit** | ✅ generation-keyed call sites (`best`/`covers_park`/`drop_superseded`/`erase_generation`) verified on the merged tree; one leak found + fixed (`session_request_read.cpp held_tokens()` — `best()` now keyed by request generation, disk tier gated like restore()) |
| **Fixes during validation** | `63171b53f` — orphaned `find_park` lambda restored (fork post-disk-shed recheck lived outside the conflict region); `b2c4c06d5` — `yh_native_round` flag distinguishing the GDN norm's two FP16-row consumers (upstream `c2c298663` native-GGUF BF16 rounding vs the fork LoRA path's bitwise-I8 invariant; detail in Test log) |
| Validation | ✅ Phase 4 gate — **PASSED** (host + server-side: ctest LoRA 13/13, regression 11/11, pytest, QA-doc host checks, canaries, perf spec-0 overhead ≈0 / merged +16% vs fork baseline, spec-8 parity within noise, reload cycle, QA-HTTP x3, prefix reuse 99.3%); full 414-test sweep 406/6/1 (native_bf16 environmental). ✅ Phase 5 batch gate — **ALL PASS** (2a–2g real engine 2026-12-26; `greedy_identity --slots` GREEDY IDENTICAL base + adapter with the new qwen4exp fixtures) |

## Status board

- [x] **Phase 0 — research & clone:** delta, overlap, pack-format compat, adapter verification, license check
- [x] **GitHub baseline:** public repo created, fork `main` pushed
- [x] **Phase 2a — baseline build:** 500/500 targets; `bin/basalt` (226 MB) + `basalt-vision`/`bench`/`device`; `.venv` via uv (9 packages)
- [x] **Phase 2b — baseline validation:** pack load ✅ → adapter register ✅ → per-request `"lora"` inference ✅ → reasoning ✅ → tool calls ✅ → speed measured (Test log)
- [x] **Phase 3 — merge** `upstream/main` (re-pinned `779aa53b6`) into fork: commit `eba30336a` on `merge/upstream-head`; 32/32 conflicts resolved per reviewed plan (spec-reviewer rounds 1–2); generation-keyed call-site audit done (1 leak fixed)
- [x] **Phase 3b — Batch-LoRA enablement (user requirement "max running 64 + fix this lora limitation"):** ✅ **DONE + FOLDED to `main` 2026-12-26 (user sign-off after the gate)** — design APPROVED (spec-reviewer 2 rounds); cut items 1–7 implemented; real-engine gate **ALL PASS** (2a–2g, 2026-12-26; `greedy_identity --slots` GREEDY IDENTICAL base + adapter). Three live-found bugs fixed along the way: PMATCH routing (`8ffc93cda`), CLI `--lora-root` gate (`b8ee7b809`), spec auto-off placement (`650ac5221`). Single-active-generation batch mode; mixed/keyless-while-selected REFUSED (400); spec auto-OFF in LoRA batch; drained-check before Bank::select; BSlot generation tags + per-slot flush on retire. Folded: `main` = `650ac5221`. Production profile wired: 64 slots × 262144 ctx (`start-8990-prod.sh`, checkpoint pool 8192 MiB), OpenCode provider `qwen-basalt-lora` with per-request `lora` body key; **E2E PASS 2026-12-26** (OpenCode → 8990 → `LORA-OK`; ufw 8990 opened).
- [x] **Phase 4 — rebuild merged engine** + re-validate — **DONE 2026-12-24**: gate PASSED (host + server-side suites; perf spec-0 overhead ≈0, merged +16% vs fork baseline; spec-8 parity vs 257.3 within noise; reload cycle + QA-HTTP + prefix-reuse parity confirmed; two findings documented with fork-control evidence). Full 414-test ctest sweep: **406 passed, 6 skipped (multi-GPU), 1 failed — `prefill_native_bf16_test`: environmental/upstream-native, NOT a merge regression** (merged `gemm.cu` + the test are byte-identical to upstream; the fork never touched either; failure = `cublasLtMatmul: cuBLAS status 15` NOT_SUPPORTED on this box's CUDA 13.1/driver/GPU combination; the test never ran here before — baseline was BUILD_TESTING=OFF). **Folded to `main` with user sign-off.**
- [x] **Phase 5 — use-case wiring:** **DONE 2026-12-26** — port 8990 batch engine (`start-8990-prod.sh`, 64 slots × 262144 ctx, checkpoint pool 8192 MiB) alongside official Basalt 8989; OpenCode provider `qwen-basalt-lora` (per-request `lora` body key, no api-key, LAN-only); ufw 8990 opened; **E2E PASS** (`opencode run` → `LORA-OK`). KV memory plan re-cut for `--max-running 64` (elastic ceiling ~1.95M tok).
- [ ] **Phase 6 — docs & review:** README kept current (living, same-session rule); architecture review + final summary pending
- [ ] **Post-fold future work:** four enhancements, risk-ordered. **item 1** (generation-aware disk conversation cache) + the runtime-LoRA drop crash fix are **FOLDED to `main`** (feat/batch-lora-future → main, 2026-12-26; real-engine gated via Launch A–D — default int8, turns k8v4, item-1 disk pass, cache-on; the 2c crash is root-caused + fixed, 0/N on re-gate). **item 2** (generation-aware PMATCH — `PMATCH <handle> <generation>` — restoring the slot-placement intelligence under runtime LoRA that v1 zero-meet forfeited) is **implemented + real-engine gated + FOLDED to `main`** (feat/batch-lora-next → main, 2026-12-26; pytest 200, slot_meets_test generation-filter case, ctest 26/26, `bin/basalt` builds, and the gate battery — batch_main token-exact under generation-aware PMATCH + switch_probe gen filter with no crash). The post-fold follow-ups folded with it: the deploy launchers resolve `bin/basalt` from the repo root (run in place from `deploy/`); the item-1 disk probe is version-controlled (`deploy/item1_disk_probe.py`) with the idle-park wait baked in. **items 3–4** (cross-slot prefix sharing under a single generation, DFlash2 batch LoRA) queued.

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

### 2026-12-24 — Phase 4: merged build + first gate pass
Box note: the box had rebooted — 8990 was already down, 8989 holds ~48 GB VRAM (not the ballooned 70), 48.7 GB VRAM free / 47 GB RAM avail / 50 GB disk. The merged engine (~14.5 GiB) fits alongside 8989 with no service stops.

- **Build** (separate dir `basalt-lora-merged`, `BUILD_TESTING=ON`, `-j 8`): **1,328 targets** (baseline was 500). Two stops, both resolved:
  1. `request_restore.cpp:399 'find_park' not declared` — the merge's conflict resolution inlined the fork's `best()` call and dropped the `find_park` lambda, but the fork's post-disk-shed recheck lives *outside* the conflict region. Fix `63171b53f`: lambda restored, both call sites use it.
  2. `ffmpeg_abi_test` — **environmental, not a merge issue**: the box has a partial FFmpeg header set (`libavformat` present, `libswscale` missing) and the upstream cmake registers the test when *any* FFmpeg header is found. No passwordless sudo for an apt fix, so the build ran with ninja keep-going and the one test is excluded from the gate (`sudo apt install libswscale-dev` restores a full-green tree later).
  → Build complete: `bin/basalt` **249,936,240 B**.
- **ctest LoRA suite: 12/13 → after fix `b2c4c06d5`: 13/13 ✅ (re-run 2026-12-24).** `gdn_lora_parity` had failed ("INT8 plane, state and history FAIL", T=1 and T=17; upstream's `check_prefix` passed → recurrence intact). **Root cause:** upstream `c2c298663` ("write native prompt activations in the GDN normalization pass") changed the norm kernel's FP16-row (`y16`/`yh`) path to BF16-intermediate rounding + FP16 saturation for its native GGUF consumer — asserted bitwise by `bf16_chunk_test`. The fork's LoRA GdnOut path keeps the norm's FP16 rows in the qkv scratch for the product to quantize + delta, and requires the **plain** FP16 rounding — bitwise the I8 path's `round_f16(val)` input. Same parameter, two semantic consumers; the merge took upstream's kernel wholesale. **Fix `b2c4c06d5`:** `yh_native_round` flag (default `true` = upstream native semantics; the fork's adapt call and the parity test pass `false`). **Re-run: `gdn_lora_parity` PASS (0.52 s), `bf16_chunk_test` PASS (0.57 s) — both consumers satisfied.**
- **Regression pattern (conversation/cache/restore/session): 11/11 ✅ (re-run on the final binary, 32.6 s). Serve pytest (`test_lora.py`, `test_openapi.py`, `test_security.py`): 57 passed + 21 subtests ✅ (re-run on the final binary).**
- **QA-doc host checks ✅:** `test_lora_reference.py` 5/5; FP64 projection probe — QSA/DeltaNet/GDN/shared rows at max_abs ~1e-16, routed 1,572,864 CPU outputs at 2.0e-07 (within the documented `2e-6 + 1e-5·|ref|` tolerance); the layer-0 QSA rejection is the expected one.
- Closed in this phase: server-side gate **DONE below**; full 414-test ctest sweep **DONE** (406/6/1, native_bf16 environmental); `greedy_identity --slots` **DONE in Phase 5** (qwen4exp fixtures `e83ca2a16` + adapter pass `ab3faff2b`; GREEDY IDENTICAL base + adapter, 2026-12-26).

### 2026-12-24 — Phase 4 server-side gate (merged engine, box 192.168.10.3)
Engine: merged build on 8990 (`start-8990.sh` with a 16 GiB VRAM guard), pack load ~10 s warm, fork LoRA serve mode confirmed in the log ("one request at a time; disk reuse off; memory prefixes isolated by adapter load"), 21 GiB VRAM free with everything resident.

- **B2 canaries — PASS:** adapter register → gen 1; `X-LoRA-Generation: 1` header; LORA-OK canary (`content: "OK"`, `finish: stop`, reasoning intact); tool call → `finish_reason: tool_calls`, `get_weather({"city": "Mumbai"})` — identical to the fork baseline.
- **B3 perf — spec-0** (fixed prompt, `max_tokens=300`, server `timings` field, temp 1.0 default): LoRA **162.7 / 161.9** decode tok/s (cold/warm) vs BASE 162.1 / 164.2 → **LoRA overhead ≈ 0**. Merged 162 vs fork-main baseline 139.8 → **+16%** from the upstream merge (caveat: the baseline's measurement method was lost in the box reboot; numbers are internally consistent, cross-method comparison approximate). Prompt cache verified: cold `cache_n: 0` → warm `cache_n: 42`.
- **B3 perf — spec-8** (`--drafter dflash2 --spec 8 --prompt-cache 6`): LoRA 243.7 (cold), 258.7 / 340.6 / 240.8 / 232.5 (warm rounds) — mean ≈ 268, median ≈ 250; BASE 256.9 / 390.2 / 283.2 / 271.5 / 256.2. Fork-main attribution baseline **257.3 sits inside the merged LoRA band → parity within method noise**; drafts observed every run (~48–60% accepted). Temp-1.0 sampling makes single runs highly variable (BASE 256→390 across rounds); the LoRA-vs-BASE gap this session is wider than the fork's 2.6% but buried in that variance — recorded honestly, not gated.
- **B5 reload cycle — PASS:** warm LoRA prompt parks (cache_n 45) → unload (gen 1 purged, registry empty) → reload → **gen 2** → same prompt with `"lora"`: **cache_n 0** (no resurrection of gen-1 prefixes) → repeat: cache_n 42 (gen-2 parks and reuses) → base path still serves. The fork's generation-isolation invariant holds on the merged tree end-to-end.
- **B6 QA-doc HTTP procedures — PASS (within-build):** `check_lora_http.py` on a dedicated QA server (doc flags: `--kv nvfp4 --max-context 8192 --reproducible --diag-fixed-experts --prompt-cache 0`): **direct (spec-0) PASS**; restart `--drafter dflash2 --spec 8` → `--draft on --against direct` **PASS** (real draft proposals, greedy bytes identical); restart `--drafter mtp --spec 8` → **PASS**. Full adapter lifecycle + isolation exercised (base/A/B logprob fingerprints distinct, generation headers, busy-check 409, invalid/duplicate loads, cold-repeat zero cache, pack SHA-256 unchanged). Section-1 pytest additions (`test_logprobs.py`, `test_lora_prefix.py`, `test_lora.py`): **46 passed**.
- **Prefix acceptance (8K two-turn, `check_lora_prefix.py`) — reuse at parity; strict byte-identity pre-fails on this machine:** cold control (prompt-cache 0) then restart with only prompt-cache 6, identical placement logs (pool=95 both). **Turn-2 warm reuse: 99.3% on BOTH builds** (4686/4717 cached, 31 new — the doc's ≥90% bar). Turn-1 cold-vs-warm greedy/logprob identity **fails on the merged tree AND on the unmerged fork-main control** (fork drifts from token 57, Δlogprob 0.81; merged from token 26, Δlogprob 0.22) → the prompt-cache setting perturbs first-turn numerics on this hardware/flag combo in the fork's own design too — **not a merge regression** (the lab's acceptance was tuned to the 8 GB lab's placement flags). Cross-build (fork-main vs merged, same cold request): greedy tokens identical for the first 57, then diverge — expected upstream numeric drift from 749 commits of kernel changes; the within-build invariants the QA gate actually checks all pass.

### 2026-12-24 — Phase 5 (Batch-LoRA): design approved + implementation first pass
- **Design**: audit (delta-application map + 2 explorer reports) → design doc → spec-reviewer round 1 (CHANGES REQUIRED, 5 blocking items: flush enumeration, drained-check + wrong FIFO claim, turns-test, mixed lengths, base-mixing) → v2 revisions → **round 2 APPROVED** (all items verified against code; 4 non-blocking notes recorded). Design of record: `Z:\.slim\deepwork\phase5-design.md` (deepwork tracker).
- **Implementation (cut items 1–6, commit `1a403e555` + compile fix `594d1fb3f`)**: startup gates lifted (batch fatal, sessions_.size()!=1, SGEN/BGEN refusal); `supports_lora()` engine-global + `Bank::selected()` accessor; INFO co-advertisement (`lora=1` + `batch_slots=N`); spec auto-off in LoRA batch; policy-1 bind validation (keyless text refused while selected; switches busy-gated); restore refusal deleted + generation offer gate; **BSlot generation tags** (4 stash points) + `Runtime::flush_lora_slots` on retire (full BSlot reset incl. swapped RAM state + kv_trim, after ckd_finish); LORA command completes checkpoint saves + prefault jobs before switching; Python: `_supported` batch-allowed, `lora=<gen>` threaded into SGEN/GEN/BGEN heads, "lora: " refusals map to 400.
- **Build + regressions on the new binary**: build clean (only the known environmental `ffmpeg_abi_test`); ctest LoRA suite **13/13**, regression pattern **11/11**, serve pytest **93 passed + 25 subtests** (incl. all pre-existing parallel tests — the head changes are inert without a binding).
- **Python fake-engine suite** (`serve/tests/test_lora_batch.py`, `de8fa722e`): the batch protocol fake + Phase 5 hooks; **7/7 stable over 4 runs** — load/list under co-advertisement, key threading + generation reflection, concurrent requests sharing one adapter, unload-while-held 409, keyless refusal while selected, keyless base after unload, generation monotonicity on reload. (Concurrency case asserts wiring, not exact token accounting — the fake's bare-T accounting across the BGEN admission/window boundary is approximate under ultra-fast requests; token-exact equality is the real engine's gate.)
- **In progress**: C++ batch unit test (`lora_session_cache_test.cpp` batch variant: BGEN into slots, generation tags, cross-generation refusal, unload flush). Pending: real-engine gate tests 2a–2g on the box, greedy_identity qwen4 fixtures, Phase 6 wiring.

- **C++ batch unit test** (`lora_session_cache_test.cpp` batch variant, `2db057dad`): **PASSES** — keyed BGEN admission + bind (refusal lifted), generation-mismatch drop (tagged conversation not offered; cold re-read proven by prefill position), keyless refusal while selected, UNLOAD retire + per-slot flush (direct state check), keyless base after detach. Two fixes came out of it: the policy-1 validation gates on **multi-slot** (`o.batch > 1`) — batch 1 and 0 are solo (FIFO-serialized, keyless may run base); and the fake models the **engine-global** bank (static registry + selection — per-instance state observed the wrong session). Suites on the final binary: ctest LoRA **13/13**, regression **11/11**, serve pytest **93+25**.
- **Phase 4 full 414-test sweep result** (recorded for completeness): 406 passed, 6 skipped (multi-GPU/UMA tests - expected on one card), 1 failed: `prefill_native_bf16_test` - `cublasLtMatmul: cuBLAS status 15` (NOT_SUPPORTED). Triage: the merged `gemm.cu` and the test file are **byte-identical to upstream@779aa53b6**; the fork never touched either; the test is upstream-added and never ran on this box before. Environmental/upstream-native on this CUDA-13.1/driver/GPU combination - **not a merge regression**.

### 2026-12-26 - Phase 5 real-engine gate: two live-found engine bugs fixed, fixtures + greedy adapter pass landed
The real-engine gate's first launches exposed two gates the unit/fake suites structurally could not see (the C++ unit tests construct the runtime directly; the Python fakes never spawn the real binary):

- **Bug 1 - PMATCH routing (`8ffc93cda`).** The Phase 5 co-advertisement emitted `batch_slots` whenever `batch > 0`, so even solo LoRA (`--max-running 1`) advertised `batch_slots=1`: the Python layer took its batch path, sent `PMATCH`, and the engine refused every request (`PMATCH is unavailable with runtime LoRA` - the matcher wire carries no generation) -> HTTP 500 on solo and batch alike. Fix: LoRA advertises the batch words only for `batch > 1` (multi-slot); `ProcessEngine._meet` returns zero-meet without sending PMATCH under `lora=1` (placement falls back to ownership/held/LRU; the engine's generation-keyed restore validates reuse, so no match is ever offered across generations). Fake test `--pmatch-err` + `test_keyed_batch_chat_never_sends_pmatch`; suite 8/8. **Live-verified solo**: keyed canary `LORA-OK`, `X-LoRA-Generation: 1`, all four solo refs 200 (500 before).
- **Bug 2 - CLI startup gate (`b8ee7b809`).** `src/program/cli/arguments.cpp` still refused `--lora-root` with `--max-running > 1` or `batch > 1` (exit 2) - a startup gate the Phase 5 cut list had missed, so no real binary could start in batch LoRA mode. Lifted (single-active-generation enforcement lives downstream: policy-1 bind validation, drained switches, spec auto-off); `--serve` + canonical-root requirements kept, disk cache forced off. `data/flags.toml` lora-root help/doc rewritten; `flag_table.inc`/`flag_help.inc`/schema/index regenerated (`tools/flags/gen.py`). Box: build clean (env ffmpeg only), ctest lora **13/13**, engine_session/flag **8/8**.
- **greedy fixtures + tooling (`e83ca2a16`, `ab3faff2b`).** `Tokenizer.from_pack` (pack `tokenizer/` sections via `ModelFile`; CLI `--pack`; `pre=qwen4` already matches the shipped pattern) + `data/bench/qwen4exp/{conv,struct,prose}.ids` (49/91/27 tokens, decode round-trip verified, `tools.test_bench_fixtures` green on box) + `prefill.ids` (the 3-line before/body/after contract `bench_main.cpp` enforces: 3 / 15055 / 5 ids, three synthesized long texts in the body, round-trip verified, used by `gpu_identity.py`). `greedy_identity.py --slots --lora-root DIR --lora NAME`: separate adapter pass - `LORA LOAD 1 NAME` after READY (requires `LORA OK 1`), `lora=1` threaded into every solo `GEN` and every BGEN head incl. BWAIT re-admissions (`batch_identity.run_slots` keyword); default off -> two-build and keyless runs byte-identical. Tool CPU tests on box: 50 OK (2 env skips).
- **Bug 3 - spec auto-off landed in the wrong place (2026-12-26, fix in this commit).** The auto-off set `o.spec = 0` inside `load/model.cpp`, but `no_spec` is derived EARLIER (`cli::normalize_speculation_options`, from the requested width), so the load path validated the raw spec: `--spec 8 --max-running 4` warned, zeroed the flag, then died with `runs its experts in verify windows: it needs --spec T (T >= 2; --serve also takes 0)`. Moved into `normalize_speculation_options` before the derivation (the normalization zeroes spec and clears the drafters together, exactly as `--spec 0` does); `load/model.cpp` keeps only a comment. Verified: the warning fires, the engine loads (`slots 4`, `spec=1 mtp_max=0 lookup=0` one-token windows).
- **Phase 5 real-engine batch gate — RUN (2026-12-26), all tests PASS** (box 8990, `start-8990-batch.sh`, merged binary `b8ee7b809+`):
  - **2a/2b batched == solo**: in-batch sequential vs 5 concurrent (4 slots, mixed lengths 30-230 tok, incl. two identical `a`s) **token-exact on all 4 prompts, both int8 and k8v4**; `X-LoRA-Generation: 1` per request. `greedy_identity --slots` (fixtures + adapter pass landed): **GREEDY IDENTICAL** solo-vs-24-batch-runs, 602 tokens, BOTH base and adapter pass (same engine process). Cross-config (solo engine vs batch engine) HTTP outputs differ on the two longer prompts - **proven numeric, not LoRA**: the BASE model shows the identical solo/batch divergence pattern (short/a identical; b/c differ) while solo reruns are bit-reproducible (4/4) and in-batch concurrency is token-exact. Cause: solo 1-token windows vs batch verify windows (8 rows) round differently - a config-shape effect upstream's own design carries, present without the adapter.
  - **2c generation switching**: gen 1 two-turn conversation → UNLOAD → keyless base serves → load second adapter (generation 2, monotonic) → its turns serve → stale gen-1 key refused **400** cleanly.
  - **2d all-slots-drained**: mid-batch (2 long generations decoding) loading a DIFFERENT adapter is refused by the engine's drained check (`engine is asleep or busy`, 400 - Python's users gate only covers unload); unload while pinned → **409** (`model_busy`); after drain both load and unload succeed.
  - **2e canaries**: keyed requests carry `lora=<gen>` end-to-end (Python BGEN/GEN heads → engine), every reply's `X-LoRA-Generation` matches, keyless text while a generation is selected → **400** with the policy-1 message.
  - **2f turns fallback**: `--kv k8v4` warns `the slots take turns (no batch kernels for this K/V)`; the whole 2a/2b battery re-passes token-exact under turns.
  - **2g realized slot count**: `--max-running 4` → `slots 4 × up to 262144 ctx, others queue`, `batch_slots_granted=4` (graceful degradation under budget not exercised - the box has 66 GiB free).
  - **Solo reproducibility**: the 4 solo refs (keyed + keyless base) are byte-identical across two runs of the current binary.
  - Note: the gate scripts (`Z:\.slim\deepwork\phase5-gate.py`, `start-8990-batch.sh`) live with the deepwork docs; `--spec 8` was launched to exercise the auto-off path live (the engine normalizes to one-token windows).

### 2026-12-26 - Item 1 real-engine gate (port 8991): battery partial PASS; 2c found a deterministic engine crash (Phase 5-era drop→zero bug — root-caused and fixed; see the next entry)

Launch A = `start-8990-batch.sh spec0 4 int8 0` with `BASALT_PORT=8991` (default config, disk tier off; prod 8990 and official 8989 untouched; user's session moved to 8989, gate proceed signaled).

- **2a/2b batch_main PASS**: 5 concurrent keyed requests (4 slots, mixed lengths) token-exact vs in-batch sequential on all four prompts, duplicate identical, `X-LoRA-Generation: 1` throughout, keyless-while-selected refused 400 with the policy-1 message.
- **2d busy_probe PASS**: loading a different adapter mid-generation refused 400 (`engine is asleep or busy`), unloading the pinned adapter refused 409 (`model_busy`), both long generations identical, load + unload succeed once drained (generation 3).
- **2c switch_probe FAIL — deterministic engine crash (attribution CORRECTED after root-cause read: NOT item 1)**: GEN2-T2's **thinking-budget wrap-up continuation** kills the engine — `zeroing slot N's state: an illegal memory access was encountered` (surfaced at `slots.cpp:167` `Engine::zero_slot`'s sync; slot 3 on run 1, slot 1 on the re-run → placement-dependent). Read-only root-cause investigation proved **item 1 inert in this config**: the gate engine ran with the conversation cache entirely OFF (no `--conversation-cache-mib`/`-disk-mib` in argv; defaults 0; every read `0 reused`; zero parks existed; the disk tier never opened) — so no restore path was in play and the whole item-1 diff (disk-gated) never ran. The crashing sequence is **Phase 5-era** (mismatch drop, `1a403e555`): the keyed gen-6 wrap-up (~72 tok, a second engine request) is placed LRU onto the slot still holding the **keyless base-era conversation** → generation-mismatch drop → eager `kv_trim(0)` (elastic release, `1024 -> 0 cells backed`) → cold-read `zero_slot` → the sticky async IMA surfaces at the sync. The crash is always exactly one elastic-release away from the zero error; zeroing mapped/pristine sessions is clean everywhere in the logs. Attribution caveat: Phase 5's 2c pass ran on a different binary, on a quiet box (8990 alone), with a different ADAPTER_B — and this crash is placement-dependent, so that pass is weak counter-evidence. Controls running: a `CUDA_LAUNCH_BLOCKING=1` re-run on the same co-tenant config (names the faulting window; compute-sanitizer is too heavy for a 35B engine). Fix direction: reorder the mismatch drop so the zero happens with cells still mapped (byte-shape-identical to the proven-clean paths) + fail-closed CUDA-error propagation around the release/zero boundary. Separate latent hole found: `each_live_ids` (conversation_cache.hpp:671-675) lacks the generation filter `best()` has (it feeds `respell_prompt`) — unreachable with the cache off, a real cross-generation hole once caching is on; carried as a cheap fail-closed fix alongside.
- **Correction to the run-1 note below's premise**: GEN1-T2-REPEAT was **cold** (`0 reused`) like Phase 5 — the conversation cache is off in the gate config, so the stamping fix's warm-restore expectation never applied here. The earlier "expectation shift" conflated the disk `write_from_session` stamp with RAM parks, which `capture()` has stamped since Phase 5.
- **Gate-tool bug found + fixed (`3911bbdc2`)**: `cmd_probe` hardcoded `http://127.0.0.1:8990/metrics` — the 2g METRIC leg was reading the **prod** engine regardless of `BASALT_BASE` (and prod's request history leaked into gate output). Now derived from `BASALT_BASE`; synced to box. The battery's chat/load results are unaffected (they all use `BASALT_BASE`). 2e/2g need a clean re-run after the fix anyway.
- **Log-sharing note**: `/home/server/.cache/basalt/<hash>/engine.log` is shared by all three engines on the box (same cache-dir hash) — attribute lines by slot count when reading crash context (gate engine = 4 slots, prod = 64).
- **Prod tuning finding** (from the misrouted METRIC read, which was prod's): the user's OpenCode session shows `pp=87930/0c` — zero prefix reuse on huge-context turns. Cause: conversation cache off by default (`--conversation-cache-mib 0`) + cross-slot sharing off in batch v1. **Tuning plan** (rides the fixed binary, after the crash fix gates): restart 8990 with a RAM conversation-cache budget (int8 KV ≈ 13 KB/token → a 200k-token park ≈ 2.4 GB; box has ~41 GiB RAM available); the RAM tier works under LoRA on any post-Phase-5 binary (`capture()` stamps parks since Phase 5), but prod waits for the crash fix because the exposure is real there: **any** keyless request (e.g. the boot window before the first adapter load, or after an unload) caches a base-era conversation, and the next keyed request landing on that slot trips the drop→trim→zero path. Disk tier (`--conversation-cache-disk-mib`) only after the item-1 disk pass (launch C) gates it. **Staged**: `start-8990-prod.sh` now passes `--conversation-cache-mib` (default 12288, env override `CONVERSATION_CACHE_MIB`) — activation rides the crash-fix gate + one prod restart on the fixed binary.

### 2026-12-26 - Crash fix landed (lazy-state ensure-mapped, `5f67afc4d` + `d3b0c4687`); re-gate run 1 inconclusive — decisive path not exercised, card too tight for a clean battery

- **Fix (root cause CONFIRMED by static closure):** under elastic KV a pool slot's entire state (GDN rows, QSA indexer rows, PLE history) is carved from one **lazy KvArena** (`load/sessions.cpp:533-541` — "its state and its first cells are ranges the first kv_back maps, and the last kv_trim gives back"). The generation-mismatch drop's eager `kv_trim(0)` **unmaps that range with the cells**, and `zero_slot`'s unconditional memsets (slot_state_zero gdn/ple; qsa_state_zero idx_tail/idx_dead) then write unmapped VA — the sticky IMA surfacing at the sync. Admission precedes the drop for a CACHED slot (`prepare_prompt` admits cached slots; `defer_admit` only for empty ones) so its `kv_back` early-returns while cells are held, and restore()'s deferred admission is skipped (`room_admitted_`) — nothing re-maps between trim and zero. **`5f67afc4d`:** `zero_slot` checks `slot_state_unmapped(b)` (new `SessionState::state_arena` + `session_state_lazy_unmapped`; set only for lazy slots b≥1 — slot 0/solo/TP/fixed are never lazy) when `kv_floor>0` and **re-backs via `slot_kv_back` before the memsets** (min 1 cell — a 0-cell map maps nothing), fail-closed (refuse-never-zero) + named CUDA-error propagation at the release/zero boundaries. The predicate is inert for solo/fixed/non-elastic/mapped states — zero behavior is unchanged across the whole clean-case population. **`d3b0c4687` (companion):** `each_live_ids` respell sources gain a REQUIRED generation filter on both tiers — a real cross-generation leak once caching is on. Box-verified: build green (env ffmpeg only), **ctest 11/11** (new: drop-sequence ordering in lora_session_cache_test, predicate decision in late_sizes_test, cross-gen each_live_ids in prefix_anchor_test + conversation_store_tier_cases). Pushed.
- **Re-gate run 1 (clean restart, no `CUDA_LAUNCH_BLOCKING` — that mode is incompatible with the 60 s stall watchdog: serialized verify-window launches exceed it, engine self-stops): INCONCLUSIVE — contaminated, decisive path NOT exercised.** (1) switch_probe's GEN2 sequence completed cleanly (all 200, wrap-ups `end=stop`, **no** zero_slot IMA) but the crash shape never fired: no keyed request landed on the base-era slot (placement), and GEN2-T2 completed in-request (reasoning 17 > budget 16 → no separate wrap-up continuation — a 1-token batching/rounding difference from the crash run). (2) batch_main failed **self-inflicted**: the readiness "hi" probe (max_tokens=1) tripped the front's thinking-budget wrap-up machinery, which raced the first LORA LOAD → "LoRA command was not acknowledged" → engine retired → keyed 400s. (3) busy_probe LONGs reached the wrap-up path (budget 1520) and died under **VRAM pressure** — "prefill: waiting for expert routing failed" + "conversation checkpoint deferred copy: an illegal memory access" → engine exit (4.9 GiB free; the user's ballooning 8989 session at 63-64 GiB is the bulk). The checkpoint-copy IMA: cascade-from-error-state or a pre-existing deferred-copy-vs-trim race — **unattributed**, needs quiet-card reproduction. (4) **The fix's new code never ran**: grep for its named messages ("backing the dropped state range" / "could not be queued" / "releasing the cells left") empty; the drop path was never hit. **No evidence the fix caused any failure.**
- **Confirmation needs:** a quiet card (VRAM headroom for the LONG phase) + a re-run that (a) waits readiness on engine-log captures (no chat probe), (b) REPEATS the crash-shape sequence until the drop path is exercised (placement is not client-forceable), (c) verifies per run: steps 200/expected-400, zero `zeroing slot`/IMA, engine alive. The full 2a-2g battery for the fold follows after that.
- **Light re-verification (2026-12-26 13:15, current engine, no restart): PASSED — fix CONFIRMED on the crash path.** 6 repeated switch-shape runs: **6/6 pass** (every step 200 / expected-400, **30 wrap-up continuations fired**, zero engine deaths, zero `zeroing slot`/IMA across the window). The engine log shows the drop path genuinely exercised: **single `1024 -> 0` releases immediately followed by `1024 cells backed` re-backs** (a keyed request landing on a mismatch-era slot → trim → `zero_slot`'s ensure-mapped re-mapping the just-unmapped lazy range), interleaved with the 4-slot flush groups from the UNLOAD steps — and zero illegal accesses. Against the pre-fix **2/2 deterministic crash** on this same sequence plus the CPU ordering tests, the fix holds. Open item for the full battery: the busy_probe checkpoint-copy IMA seen under VRAM pressure (cascade vs pre-existing deferred-copy-vs-trim race) — settles when the 2a-2g battery runs on a quiet card.
- **Launch-A clean battery (2026-12-26 13:21, quiet card after the 8989 restart freed ~64 GiB): ALL GREEN.** Fresh gate engine (fixed binary, default int8, engine-log readiness — no chat probe): batch_main (2a/2b) token-exact + duplicate identical + keyless 400; busy_probe (2d) load/unload-busy 400/409 + both LONG 2048 identical + drained load/unload; switch_probe (2c) every step correct with the thinking-budget wrap-ups firing and completing (`end=stop`), no engine death, no IMA; probe (2e/2g) METRIC correctly from the gate port (batch_slots 4, lora 1); engine-error grep empty. Run 1's contamination (readiness chat probe + VRAM pressure) is fully replaced — and run 1's busy_probe checkpoint-copy IMA did **not** recur on the quiet card (a cascade from the VRAM-pressure expert-routing failure, not an independent bug; open item resolved). The crash fix + regression are formally gated on the default config. Remaining re-gate: cache-on shape (launch D), turns k8v4 (B), disk pass (C), then the prod tuning restart.
- **Launch D (cache-ON tuned-config validation): GREEN.** Gate engine with `--conversation-cache-mib 4096`: batch_main + busy_probe + switch_probe all correct (wrap-ups complete, no death/IMA — the crash fix holds with the cache tier on, exercising park/restore/erase_generation alongside the drop path). METRIC conversation tier **active and restoring** (`cache_mib: 4096, restored: 58, restored_ms: 4.7` — 58 tokens restored from parked conversations; per-request `cached_tokens` staying 0 is the separate prompt-cache metric, not the conversation tier). The tuned config shape is validated — prod may carry `--conversation-cache-mib`. Next: the prod tuning restart + verification, then turns (B) / disk (C) for the fold.
- **Prod tuning restart (8990) VERIFIED — RAM conversation-cache tier ARMED + live.** Prod restarted on the crash-fixed binary with the staged `--conversation-cache-mib 12288` (64 slots, checkpoint pool 8192 MiB): engine healthy, keyed LoRA canary returns `LORA-OK` with `X-LoRA-Generation: 1`, keyless-while-selected refused (400), no engine errors. Metrics confirm the tier `cache_mib: 12288, cache_slots: 4` (disk tier off). The `parked`/`restored` runtime counters read absent at idle because conversation telemetry is emitted **only on park/restore/drop/pressure events** (`report_conversations()`) — none had occurred yet at 64 free slots with tiny prompts; the restore path itself was validated in Launch D (`restored: 58`). Source-checked that the tier is genuinely **enabled** under prod's config: `--spec 0` keeps the default `prompt_cache=6` alive (the `arguments.cpp` zeroing cascade that would disable caching does not fire), so `--conversation-cache-mib 12288` is armed and will park/restore on real huge-context sessions. Deep cache-hit confirmation on a live OpenCode session is deferred to real use (GPU courtesy: the card was tight — prod 64-slot + the user's 8989 session — so the turns (B) / disk (C) gate launches wait for a quiet card).
- **Launch B (turns k8v4, item 2f): GREEN.** Gate engine on `--kv k8v4` — the turns-fallback KV path (k8v4 runs per-slot solo windows rather than packed batch segments): batch_main token-exact `conc==seq` on every prompt, busy_probe (both LONG 2048-tok identical; the k8v4 turns path is slower than int8-packed but correct), switch_probe full gen1→gen2 switch with wrap-ups completing and no IMA (crash fix holds under k8v4), METRIC confirms `kv: k8v4` + batch_slots 4 + prefix reuse (`reused=39`). Engine-error grep empty. VRAM for this was freed by restarting the 8989 official-Basalt engine (user-authorized; a supervisor auto-respawned it) — its ~64 GiB elastic-KV balloon reset and the session's 180k-token context re-prefilled in 4.7 s. Remaining fold-gate item: Launch C (item-1 disk pass).
- **Launch C (item-1 disk pass) — GREEN, all 4 phases on the real engine.** The disk-cache probe needed a redesign: a lone conversation on free slots never parks (parking needs `kParkAfterBusy` = 15 s idle or slot-reuse eviction), so an immediate graceful stop spilled nothing. After gen1's conversation, waiting out the idle grace lets it park → flow to the disk tier (`parks auto`); **phase a** leaves 4 `.bcs` records on disk. **Phase b** (restart same store): the disk index counts `2 conversations of this model`, and gen1's replay reads back — `conversation cache: read 30/51 tokens from disk`, `disk_restored: 3`. **Phase c** (generation filter): gen2 (qwen4-opencode-b) on the *same text* stays cold (`cached_tokens: 0`, no read-back) while gen1-again is warm (`cached_tokens: 33/54`, `read … tokens from disk`) — `disk.best` is keyed by `request_lora_generation`, so records never cross generations. **Phase d**: unloading gen1 fires `erase_generation` — the store shrinks 10 files/257 M → 2 `.shared`/8 K, `disk_files 4→0` — and gen2 still serves. The engine's own startup line confirms "disk reuse keyed by adapter generation". Item-1 (generation-tagged disk records) is validated end-to-end. **Fold gate complete: A + B + C + D all GREEN** — `feat/batch-lora-future` is **folded into `main`** (fast-forward `d6b92a1c7` → `5bad122f1`, 18 commits, pushed; the crash fix, item-1 generation-tagged disk cache, prod tuning, and gate tooling all land on `main`).

### Pending (to be filled in)
- [x] Baseline build completion + `bin/basalt` + `.venv` verification — DONE (above)
- [x] Fork engine loads the v2 NVFP4 pack — DONE (19.6 GiB, 6.9 s)
- [x] Adapter registers via `/v1/load_lora_adapter`; `X-LoRA-Generation` observed — DONE (gen 1)
- [x] Chat completion with `"lora":"qwen4-opencode"` returns sane output; reasoning/tool fields intact — DONE
- [x] Drafter-enabled speed run (`--drafter dflash2 --spec 8 --prompt-cache 6`) in LoRA mode — DONE pre-merge on fork-main (257.3 tok/s; attribution baseline)
- [ ] Context ceiling probe beyond 256K on fork base (1M is what official v0.10.0 does)
- [ ] Post-merge rebuild: same tests re-run on merged engine (upstream HEAD) — 🚧 in progress (build + host suites done; `gdn_lora_parity` re-run + server-side gate pending — Test log 2026-12-24)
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
