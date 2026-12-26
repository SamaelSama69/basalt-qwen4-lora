#!/usr/bin/env python3
"""GPU regression for item 3: cross-slot KV prefix sharing under runtime LoRA.

    cross_slot_lora_test.py ENGINE MODEL.basalt [ENGINE ARGS...]

Modeled on deepseek_slot_prefix_test.py, under --lora-root with two synthetic adapters:

  * two requests sharing a long prefix, both keyed to the SAME generation, in different batch slots:
    the second reuses the first's root checkpoint cross-slot (REUSED n >= the shared prefix);
  * the same prompt keyed to a DIFFERENT generation: no cross-slot reuse (cold read), no crash - the
    wrong-generation slots are never sources (bs[slot].generation gate, item 3);
  * the first batch request cold-reads although the solo session holds a sharing conversation: slot 0
    and the solo chain are excluded under LoRA in v1.

Correctness acceptance is warm-vs-warm, not solo-vs-batch: every reuse run (root-checkpoint source in
slot 2, a deeper source in slot 3, and three determinism-loop repeats under varied pre-history, so
the destination slot's recycled KV differs each time) must produce a token-identical reply, all in
this one engine process.  Comparing batch tokens against a SOLO reference (the original acceptance)
crosses window families and is exposed to box-state chaos - near-tie positions flip between runs -
so it was replaced (gate run-1 + the E3/E4 box diagnosis).  Determinism rides on --diag-fixed-experts
(fixed expert residency: the CPU pool computes every row, so the residency-dependent dispatch cannot
flip) + --reproducible (fixed costs) + greedy + fixed LCG weights.

Requires a GPU and a model pack with runtime LoRA (qwen4exp).  The adapters are synthetic (the QSA
targets, r=8 - the shape tests/models/qwen4exp/lora_reference.py writes); their weights only need to be
fixed per generation, so the fill is a deterministic LCG, not a trained adapter.
"""
import json
import struct
import sys
import tempfile
from pathlib import Path

from batch_stop_test import Engine

# The QSA layers and the attention targets of the synthetic fixtures (lora_reference.SHAPES/QSA).
LAYERS = range(3, 40, 4)
SHAPES = {"q_proj": (2048, 8192), "k_proj": (2048, 512), "v_proj": (2048, 512), "o_proj": (4096, 2048)}
RANK = 8


def fixture(name):
    path = Path(__file__).resolve().parents[2] / "data" / "bench" / (name + ".ids")
    return [int(t) for t in path.read_text().replace(",", " ").split()]


def _fill(shape, seed):
    """Deterministic fp16 weights in about [-0.05, 0.05): fixed per adapter, so greedy runs are repeatable."""
    out = bytearray()
    x = seed & 0x7FFFFFFF
    for _ in range(shape[0] * shape[1]):
        x = (1103515245 * x + 12345) & 0x7FFFFFFF
        out += struct.pack("<e", (x / 0x7FFFFFFF - 0.5) * 0.1)
    return bytes(out)


def write_adapter(directory, seed):
    """A synthetic PEFT adapter of the shape the engine's loader accepts (lora_reference.write_fixture)."""
    directory.mkdir(parents=True, exist_ok=True)
    config = {"base_model_name_or_path": "Qwen/Qwen4-35B-A3B", "peft_type": "LORA", "r": RANK,
              "lora_alpha": 2 * RANK, "bias": "none", "target_modules": list(SHAPES)}
    (directory / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
    tensors = {}
    at = seed
    for layer in LAYERS:
        for module, (n_in, n_out) in SHAPES.items():
            for side, shape in (("A", (RANK, n_in)), ("B", (n_out, RANK))):
                at += 1
                name = (f"base_model.model.model.language_model.layers.{layer}"
                        f".self_attn.{module}.lora_{side}.weight")
                tensors[name] = (list(shape), _fill(shape, at))
    header, blob, offset = {}, bytearray(), 0
    for name in sorted(tensors):
        shape, data = tensors[name]
        header[name] = {"dtype": "F16", "shape": shape, "data_offsets": [offset, offset + len(data)]}
        blob += data
        offset += len(data)
    header["__metadata__"] = {"format": "pt"}
    raw = json.dumps(header).encode("utf-8")
    (directory / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(blob))


def sgen(eng, slot, gen, ids, max_new=8):
    """A solo-style GEN in `slot` keyed to `gen`; the tokens it reused and the reply it wrote."""
    eng.send(f"SGEN {slot} {max_new} temperature=0 lora={gen} " + ",".join(map(str, ids)))
    reused, toks = -1, []
    while True:
        f = eng.read().split()
        if f[0] == "REUSED":
            reused = int(f[1])
        elif f[0] == "T":
            toks.append(int(f[1]))
        elif f[0] == "DONE":
            if f[5] == "cancel":
                raise RuntimeError(f"the solo request was cancelled: {f}")
            return reused, toks


def admit(eng, slot, gen, ids, active, btoks, max_new=16):
    """A BGEN into `slot` keyed to `gen`: the tokens it reused and the tokens it wrote (as batch_stop_test's)."""
    eng.send(f"BGEN {slot} {max_new} temperature=0 lora={gen} " + ",".join(map(str, ids)))
    reused = None
    toks = []
    while True:
        f = eng.read().split()
        if f[0] == "REUSED":
            reused = int(f[1])
        elif f[0] == "T":
            toks.append(int(f[1]))
        elif f[0] == "BT":
            btoks[int(f[1])].extend(int(x) for x in f[2:])
        elif f[0] == "BDONE":
            active.discard(int(f[1]))
        elif f[0] == "BADM":
            assert int(f[1]) == slot, f
            cont = int(f[2])
            btoks[slot] = toks
            if cont in (1, 2):
                active.add(slot)
            return reused, cont


def drain_batch(eng, active, toks):
    while active:
        f = eng.read().split()
        if f[0] == "BT":
            toks[int(f[1])].extend(int(x) for x in f[2:])
        elif f[0] == "BDONE":
            active.discard(int(f[1]))


def main():
    engine, model, *extra = sys.argv[1:]
    # The deepseek test's odd boundary: the shared prefix carries no turn token, so the root checkpoint
    # lands right after it (prompt-cache-root 2048) and both prompts share exactly that checkpoint.
    root = [t for t in fixture("prefill") if t != 9][:2049]
    first = root + [9, 12] + fixture("conv") + [9, 13, 5]
    second = root + [9, 12] + fixture("struct") + [9, 13, 5]
    # Pre-history variants for the determinism loop: each shares the root checkpoint with `second` but
    # diverges after it (and they diverge from each other), so the destination slot's recycled KV - the
    # bytes its previous request left behind - differs from iteration to iteration.
    mids = [fixture("conv"), fixture("struct"), fixture("conv")]
    with tempfile.TemporaryDirectory() as tmp:
        bank = Path(tmp) / "lora"
        write_adapter(bank / "A", 13)
        write_adapter(bank / "B", 37)
        log = Path(tmp) / "engine.log"
        args = [engine, "--model", model, "--serve", "--max-running", "4", "--lora-root", str(bank),
                "--prompt-cache", "4", "--prompt-cache-root", "2048", "--conversation-cache-mib", "0",
                "--turn-token", "9", "--max-context", "8192",
                # Two flags inherited from the deepseek pattern are invalid for qwen4 and were
                # dropped after box diagnosis (each exits 2 before READY):
                #   --no-prompt-skip: prompt-skip tiers are deepseek41-only; qwen4exp's flag
                #     table has no row ("unknown argument").
                #   --diag-tier-frozen: qwen4exp's resolve_model_options rejects every
                #     diag-tier-* flag -- its expert cache sets a total slot count, not
                #     per-layer limits (src/models/qwen4exp/cli/options.cpp:33-39).
                # Determinism rides on --diag-fixed-experts (no expert is ever in VRAM: the CPU
                # pool computes every row, so the residency-dependent dispatch cannot flip) +
                # --reproducible (fixed costs) + greedy + fixed LCG weights, in one process.
                "--diag-fixed-experts", "--reproducible"]
        # The item-3 default is one-token windows.  Item-4's G3 re-runs this scenario with the drafter on
        # by passing --drafter dflash2 --spec 8 in `extra`; the hardcoded --spec 0 would collide with it,
        # so it yields whenever extra carries a spec of its own.
        if "--spec" not in extra:
            args += ["--spec", "0"]
        args += list(extra)
        eng = Engine(args, log)
        try:
            eng.send("LORA LOAD 1 A")
            assert eng.read() == "LORA OK 1"
            eng.send("LORA LOAD 2 B")
            assert eng.read() == "LORA OK 2"
            # 1. A solo run of `second` in slot 0 under generation 1: cold (n == 0).  Slot 0 now holds a
            # sharing conversation - the exclusion check below needs it.  (Its tokens are NOT compared
            # against the batch runs: solo-vs-batch crosses window families - see the module docstring.)
            n, reference = sgen(eng, 0, 1, second)
            assert n == 0 and reference, (n, reference)
            # 2. `first` in slot 1 (generation 1): cold - the solo session's sharing conversation is not a
            # cross-slot source under LoRA in v1 (slot 0 and the solo chain are excluded).
            active, btoks = set(), {}
            n, c = admit(eng, 1, 1, first, active, btoks)
            assert n == 0, n
            drain_batch(eng, active, btoks)
            # 3. `second` in slot 2 (generation 1): the cross-slot reuse - slot 1's root checkpoint is the
            # source (the tiers are off, slot 0 holds no slot conversation, slot 3 is empty).
            n, c = admit(eng, 2, 1, second, active, btoks)
            assert n >= len(root) and c in (1, 2), (n, c)
            drain_batch(eng, active, btoks)
            t_ref = list(btoks[2])
            assert t_ref, t_ref
            # 4. Warm-vs-warm, the sound correctness comparison: `second` again in slot 3 (generation 1).
            # Its possible sources are deeper than slot 2's was (slot 2's full conversation, or slot 1's
            # root) - same family, same generation, different source depth - so the reply must be
            # token-identical to step 3's whatever the engine picks.
            n, c = admit(eng, 3, 1, second, active, btoks)
            assert n >= len(root) and c in (1, 2), (n, c)
            drain_batch(eng, active, btoks)
            assert btoks[3][:len(t_ref)] == t_ref, (btoks[3], t_ref)
            # 5. The same prompt keyed to generation 2 in slot 3: the generation switch is allowed once the
            # slots drained; the generation-1 slots (1, 2 and 3) are never sources - cold read, no crash.
            n, c = admit(eng, 3, 2, second, active, btoks)
            assert n == 0 and c in (1, 2), (n, c)
            drain_batch(eng, active, btoks)
            # 6. Determinism loop: the reuse runs three times under three different pre-histories, so the
            # destination slot's recycled contents differ each time; one process under fixed placement -
            # the tokens must stay identical to step 3's.  Slot 1 gave back at the switch above, so its
            # root checkpoint is re-established first.  (The setup runs assert no continuation code -
            # step 2's precedent - the acceptance runs below do.)
            admit(eng, 1, 1, first, active, btoks)
            drain_batch(eng, active, btoks)
            for i in range(3):
                q = root + [9, 12] + mids[i] + [9, 20 + i, 5]
                admit(eng, 2, 1, q, active, btoks)
                drain_batch(eng, active, btoks)
                n, c = admit(eng, 2, 1, second, active, btoks)
                assert n >= len(root) and c in (1, 2), (n, c)
                drain_batch(eng, active, btoks)
                assert btoks[2][:len(t_ref)] == t_ref, (i, btoks[2], t_ref)
            text = log.read_text(errors="replace")
            assert "slot 1 gave back" in text, text
        finally:
            eng.stop()
    print("Cross-slot prefix reuse under runtime LoRA (same-generation REUSED + warm-vs-warm token identity, "
          "different-generation cold, slot-0 exclusion, determinism loop) passed")


if __name__ == "__main__":
    main()