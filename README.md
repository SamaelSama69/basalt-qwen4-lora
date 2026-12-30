<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png">
    <img alt="Basalt Qwen4 LoRA" src="assets/basalt-lockup-light.png" width="520">
  </picture>
</p>

<h1 align="center">Basalt · Qwen4 runtime LoRA on Blackwell</h1>

<p align="center">
  <b>64 concurrent runtime-LoRA requests - multi-adapter - on a single GPU - token-exact, crash-free, 1M context.</b><br>
  A merge of the ReGo2552 runtime-PEFT-LoRA fork with the latest upstream Basalt, tuned for a local
  OpenCode coding agent on one RTX PRO 6000 Blackwell.
</p>

<p align="center">
  <img alt="License MIT" src="https://img.shields.io/badge/license-MIT-blue?style=flat-square">
  <img alt="Model Qwen4-35B-A3B" src="https://img.shields.io/badge/model-Qwen4--35B--A3B-6e5494?style=flat-square">
  <img alt="GPU RTX PRO 6000 Blackwell" src="https://img.shields.io/badge/GPU-RTX%20PRO%206000%20Blackwell-76b900?style=flat-square">
  <img alt="Concurrent slots 64" src="https://img.shields.io/badge/concurrent%20slots-64-orange?style=flat-square">
  <img alt="Context 256K prod / 1M native" src="https://img.shields.io/badge/context-256K%20prod%20%C2%B7%201M%20native-informational?style=flat-square">
  <img alt="Tests 200 pytest + 26 ctest" src="https://img.shields.io/badge/tests-200%20pytest%20%C2%B7%2026%2F26%20ctest-success?style=flat-square">
  <img alt="Status gated and folded to main" src="https://img.shields.io/badge/status-gated%20%C2%B7%20folded%20to%20main-success?style=flat-square">
</p>

---

## What this is

Official **Basalt** has no LoRA support — feature request
[jesdga95/basalt#418](https://github.com/jesdga95/basalt/issues/418) is open and both candidate PRs
were closed unmerged ([#1897](https://github.com/jesdga95/basalt/pull/1897),
[#1481](https://github.com/jesdga95/basalt/pull/1481)). The
[ReGo2552 fork](https://github.com/ReGo2552/basalt-qwen4-lora) adds hot-swappable runtime PEFT LoRA
for the Qwen4-35B-A3B family, but caps it at **one active request**. This repo rebases that
capability onto the **latest** upstream Basalt (post-v0.11.0) and lifts the cap to a **64-slot
batch** that serves **multiple adapters concurrently** — per-request keys, per-window table
publish — so a local OpenCode agent can run many concurrent, adapter-keyed requests across several
adapters on one Blackwell card without sacrificing token-exact correctness.

## Demo (real captured output)

Animated render of a **live** session against the production engine on `:8990` — a keyed LoRA
request, an 8-concurrent burst, and the engine snapshot. Styled for legibility; every line is real
captured output, nothing fabricated.

<p align="center">
  <img alt="Live serving demo: keyed LoRA request, 8 concurrent burst, engine snapshot" src="assets/readme-demo.gif" width="760">
</p>

> **8/8 concurrent keyed-LoRA requests → HTTP 200 in 7.15 s wall** (fully parallel; serial would be
> ≈ 53 s). Keyed request returns `LORA-OK` with `X-LoRA-Generation: 1`.

## Verified

Real output from the test suite and the running engine — styled for legibility, nothing fabricated.

<p align="center">
  <img alt="Verification gate: 200 pytest passed, 26/26 ctest, real-engine batch battery all pass and token-exact" src="assets/readme-validation.png" width="620">
</p>

<p align="center">
  <img alt="Engine snapshot: 64 batch slots, int8 KV, 262144 context, 12 GiB conversation cache, qwen4-opencode adapter" src="assets/readme-metrics.png" width="560">
</p>

## Highlights

- **Runtime LoRA on Blackwell** — hot-swappable PEFT adapters for Qwen4-35B-A3B on the Basalt
  engine, selected **per request** via a `lora` body key. A request without the key - text or image - runs the base model (generation 0), even while adapters
  are loaded; keyed images carry their generation for the picture rows the same way. (On the two-port
  gate, intent is by port: the LoRA port always keys its traffic, the base port never does.)
- **64-way concurrency *with* the adapter** — the fork's design limit was `--max-running 1`; this
  merge delivers a 64-slot batch that stays **token-exact** (`greedy_identity` proves base ≡ adapter).
- **Concurrent multi-adapter serving** — several adapters stay loaded and co-resident; requests
  keyed to different adapters interleave in the same batch (each window publishes its generation's
  LoRA table, stream-ordered — no engine-wide switch, no drain between adapters). Gate-proven:
  concurrent traffic to two distinct adapters is per-adapter token-identical to each adapter's
  alone run. Routed-expert adapters keep their single mapped window: one at a time, and alone.
- **Generation-keyed caching** — conversation cache (RAM + disk tiers) and prefix cache are tagged by
  adapter *generation*, so switching adapters never reuses another generation's KV. **Crash-free**
  generation switching (`switch_probe` gen1→gen4, no IMA).
- **1M native** on a single RTX PRO 6000, with int8 elastic KV.
- **Gated & folded** — every claim sits behind a real-engine gate; 200+ tests; merged with the latest
  upstream Basalt.

## Architecture

```mermaid
flowchart TD
    OC["OpenCode client<br/>coding agent"]
    subgraph SRV["basalt serve :8990 — Python / FastAPI"]
        API["OpenAI + Anthropic API<br/>/v1/chat/completions"]
        REG["LoRA adapter registry<br/>generation-tagged, hot-swap"]
    end
    subgraph ENG["C++ engine — qwen4exp"]
        SCH["Batch scheduler<br/>64 slots × 256K ctx"]
        KV["KV cache<br/>int8, elastic"]
        LORA["Runtime PEFT-LoRA<br/>per-request select"]
        CC["Conversation cache<br/>RAM tier + disk tier<br/>keyed by generation"]
        PC["Prefix cache<br/>+ DFlash2 drafter"]
    end
    GPU["RTX PRO 6000 Blackwell<br/>sm_120 · 96 GiB"]
    OC -->|"per-request body: lora"| API
    API --> REG
    API --> ENG
    SCH --> KV
    SCH --> LORA
    LORA --> CC
    SCH --> PC
    KV --> GPU
    LORA --> GPU
```

## Results

Every number is traceable to a real gate or a live measurement — no marketing rounding.

| Metric | Value | Basis |
|---|---|---|
| Concurrent keyed-LoRA requests | **64 slots** | prod `:8990` config (`batch_slots 64`) |
| Batch correctness | **token-exact** | `batch_main` + `greedy_identity` gates (base ≡ adapter) |
| Live concurrent burst | **8/8 HTTP 200 in 7.15 s** | prod `:8990`, parallel (serial ≈ 53 s) |
| Decode throughput | **same as v0.10.0 basalt** | item-2 real-engine gate |
| Unit / integration tests | **200 pytest · 26/26 ctest** | gated |
| Generation switching | **crash-free** | `switch_probe` gen1→gen4, no IMA |
| Context | **256K prod · 1M native** | prod config + NVFP4 pack |
| Prefix reuse | **reused=39** (99.3% Phase 4) | gate + Phase 4 gate |
| *Reference — official Basalt, no LoRA* | *1,058 tok/s decode · 44,296 tok/s prefill* | *v0.10.0 `/metrics`, same pack/box* |

## Quick start

```bash
# tools (once): cmake >= 3.30, ninja, uv, gcc >= 13, CUDA >= 13.0 toolkit
git clone https://github.com/SamaelSama69/basalt-qwen4-lora.git
cd basalt-qwen4-lora
export PATH="$HOME/.build-tools/bin:$PATH"          # cmake / ninja / uv
export CUDA_HOME=/usr/local/cuda-13.1

cmake --preset release \
  -DBASALT_MODELS=qwen4exp -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DBUILD_TESTING=OFF -DBASALT_UV="$HOME/.build-tools/bin/uv" \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
cmake --build build -j 8        # -j caps RAM: each compile can take ~1 GB
```

Serve the pack and register an adapter (adapters live in subfolders of `--lora-root`):

```bash
bin/basalt serve /path/to/Qwen4-35B-A3B-NVFP4.basalt \
  --alias Qwen4-35B-A3B-AWQ-W4A16 --host 0.0.0.0 --port 8990 \
  --max-running 64 --max-context 262144 --kv int8 \
  --drafter dflash2 --spec 8 --prompt-cache 6 \
  --lora-root /path/to/adapters-root --lora-vram-mib 32 --vision dynamic --gpu 0

# register once (idle), then select per request:
curl -fsS http://127.0.0.1:8990/v1/load_lora_adapter \
  -H 'Content-Type: application/json' -d '{"lora_name":"qwen4-opencode"}'
curl -fsS http://127.0.0.1:8990/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-AWQ-W4A16","lora":"qwen4-opencode",
       "messages":[{"role":"user","content":"Reply with OK only"}]}'
```

**OpenCode wiring** (the model `body` injects the per-request `lora` key):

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

More: [`docs/building.md`](docs/building.md) · [`docs/running.md`](docs/running.md) ·
[`docs/api.md`](docs/api.md) — and the full engineering history (status board, merge audit, dated
test log) in [`docs/DEVLOG.md`](docs/DEVLOG.md).

## Tech stack

| | |
|---|---|
| **Engine** | C++20 / CUDA 13.1 (sm_120), cmake + ninja — `basalt`, `basalt-bench`, `basalt-vision` |
| **Server** | Python 3.12 (FastAPI/uv) — OpenAI + Anthropic API, stats page, `serve/lora.py` |
| **Model** | Qwen4-35B-A3B NVFP4 `.basalt` pack (format v2, ~33 GiB), 1M native context |
| **Adapter** | [`harness-hub/Qwen4-35B-A3B-opencode-adapted`](https://huggingface.co/harness-hub/Qwen4-35B-A3B-opencode-adapted) (Apache-2.0), PEFT r=32 α=64 |
| **Hardware** | NVIDIA RTX PRO 6000 Blackwell Workstation (96 GiB), AMD Threadripper PRO 9995WX |
| **Client** | [OpenCode](https://opencode.ai) coding agent |

## Provenance & attribution

| Layer | Source | License |
|---|---|---|
| Inference engine | [jesdga95/basalt](https://github.com/jesdga95/basalt) — local engine for NVIDIA Blackwell | MIT, © 2026 Jesús Gulfo |
| Runtime LoRA + prefix caching | [ReGo2552/basalt-qwen4-lora](https://github.com/ReGo2552/basalt-qwen4-lora) (fork of Basalt `7e8de8d`) | MIT |
| This merge & tuning | Sham Solanki, Dec 2026 | MIT |
| LoRA adapter weights | [harness-hub/Qwen4-35B-A3B-opencode-adapted](https://huggingface.co/harness-hub/Qwen4-35B-A3B-opencode-adapted) | Apache-2.0 |
| Model pack | Qwen4-35B-A3B NVFP4 Basalt pack | per Qwen / upstream terms |

The fork's original README is preserved as [`README-fork.md`](README-fork.md). The full engineering
history — status board, merge audit, dated test log — lives in [`docs/DEVLOG.md`](docs/DEVLOG.md).

## Links

- Upstream engine: https://github.com/jesdga95/basalt
- LoRA fork: https://github.com/ReGo2552/basalt-qwen4-lora
- Adapter: https://huggingface.co/harness-hub/Qwen4-35B-A3B-opencode-adapted
- HF harness-adapters blog: https://huggingface.co/blog/qwen4-harness-adapters
- Basalt LoRA feature request: https://github.com/jesdga95/basalt/issues/418
