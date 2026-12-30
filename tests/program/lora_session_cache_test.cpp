// The real solo dispatcher, parser, prefix matcher and request loop over a CPU stand-in.
// Its rolling state depends on every processed ID and the selected generation.
#include "session_runtime.hpp"

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace {
using namespace basalt;
using namespace basalt::model;
using namespace basalt::program::serve;

void require(bool ok, const char* text) {
    if (!ok) {
        std::printf("FAIL: %s\n", text);
        std::exit(1);
    }
}

struct TestModel final : LoadedModel {
    ModelDesc desc_;
    TestModel() { desc_.n_vocab = 32000; }
    const ModelDesc& desc() const override { return desc_; }
    Result plan(const LoadRequest&, core::LoadPlan&, std::vector<std::unique_ptr<ModelSession>>&) override { return {}; }
    Result attach(const LoadRequest&, std::vector<std::unique_ptr<ModelSession>>&) override { return {}; }
};

struct TestSession final : ModelSession {
    // The engine-global adapter registry and selection: the real bank is one for every session, so the fake
    // models both as shared state.  Reset at the start of each run.
    static inline std::set<uint64_t> registered{1, 2};
    static inline uint64_t bound = 0;
    // Item 3 (the cross-slot runs): the model copies cells between its sessions, so a selected cross-slot
    // source really resumes; the BYIELD run also yields its prompt read cooperatively.  Off everywhere
    // else: the runs above keep the no-copy, no-yield behavior their expectations were cut against.
    static inline bool cells_copy = false;
    static inline bool yieldable = false;
    uint64_t owner = 0, checksum = 0;
    int64_t first = -1, held = 0;

    int64_t draft_from = -1;
    bool draft_keep_live = false;
    // The KV bookkeeping the runtime asks of this session: the generation-mismatch drop trims the slot's KV to
    // zero before the cold read (Request::restore), and the stand-in records it.  The first read of the new
    // conversation runs `on_first_read`: the drop must have cleared the BSlot and reset its generation by then
    // (the engine's zero_slot backs the dropped slot's lazy state range again before its memsets - the predicate
    // and the ordering are the engine's; the stand-in records what it can see of the sequence).
    std::vector<int64_t> trims;
    std::function<void()> on_first_read;
    void kv_trim(int64_t positions) override { trims.push_back(positions); }
    void begin_lora_draft(int64_t resume, bool keep_live = false) override {
        draft_from = resume;
        draft_keep_live = keep_live;
    }
    bool supports_lora() const override { return true; }
    uint64_t lora_generation() const override { return bound; }
    // The stand-in's live generation is the bound one; lora_any_active mirrors bound != 0.
    bool lora_any_active() const override { return bound != 0; }
    bool unload_lora(uint64_t generation, std::string&) override { return registered.erase(generation) != 0; }
    bool set_lora(uint64_t generation, std::string&) override {
        if (generation && !registered.count(generation)) return false;
        bound = generation;
        return true;
    }
    Result set_logit_bias(const float*) override { return {}; }
    // Item 3's stand-in for the KV-layer copy: the target session takes the source's state - its generation
    // with it.  A wrong-generation source never reaches here (the restore filter refuses it); were one to,
    // the owner check in read() would fail on the mismatch.
    bool copies_cells() const override { return cells_copy; }
    Result copy_cells_from(ModelSession& from, int64_t positions) override {
        if (auto* src = dynamic_cast<TestSession*>(&from)) owner = src->owner;
        held = positions;
        return {};
    }
    Result running_state(int64_t pos, bool save, core::RunningState& s) override {
        // The stand-in keeps no device state: an empty running state, so a checkpoint with no state
        // restores as a zero-byte state.
        (void) pos; (void) save; (void) s; return {};
    }
    Result set_history(const int32_t* tokens, int64_t n) override {
        (void) tokens;
        held = n;   // the tokens a cross-slot copy mounted
        return {};
    }
    bool prefill_yieldable() const override { return yieldable; }
    void read(int64_t at, const int32_t* tokens, int n) {
        if (first < 0) first = at;
        if (!at) {
            owner = bound; held = 0; checksum = bound;
            if (on_first_read) on_first_read();
        }
        require(at == held, "gap in the live history");
        require(owner == bound, "another generation's state reused");
        for (int i = 0; i < n; ++i) checksum = checksum * 257 + tokens[i];
        held += n;
    }
    Result prefill_chunk(const PrefillRequest& r) override {
        // The BYIELD run's cooperative read: the engine asks (r.yield) before the rest of the chunk is
        // queued; when it says yes the read gives way at the rows committed so far.
        if (r.yield && r.yield->requested && r.n_tokens > 1) {
            const int got = std::min<int>(200, r.n_tokens);
            read(r.pos, r.tokens, got);
            if (r.yield->requested(got, r.chunk_rows)) {
                r.yield->tokens = got;
                return {};
            }
            read(r.pos + got, r.tokens + got, r.n_tokens - got);
            return {};
        }
        read(r.pos, r.tokens, r.n_tokens);
        return {};
    }
    Result decode_window(const DecodeRequest& r) override {
        read(r.pos, r.tokens, r.n_tokens);
        require(r.n_tokens == 1 && r.next_token != nullptr, "expected direct decode");
        *r.next_token = 90 + static_cast<int32_t>(checksum % 8);
        return {};
    }
};

void run(bool lora, int cache) {
    TestSession::registered = {1, 2};
    TestSession::bound = 0;   // the engine-wide selection starts at base
    program::CommonOptions options;
    options.batch = 1;
    options.max_context = 8192;
    options.spec = 0;
    options.prompt_cache = cache;
    options.lora_root = lora ? "synthetic" : "";
    options.conversation_cache_min_tokens = 128;   // isolate live hits from parked-image hits
    core::ModelFile file;
    Started started;
    started.model = std::make_unique<TestModel>();
    auto s = std::make_unique<TestSession>();
    auto& sess = *s;
    started.sessions.push_back(std::move(s));
    std::string err;
    SessionRuntime rt(options, file, err, started);
    rt.text_tokenizer_note = "ids only";
    require(rt.init_before_input() == 0, "initialization");
    rt.last_lora_generation = 2;
    const auto command = [&](std::string line) {
        rt.in_lines.push_back(std::move(line));
        require(rt.dispatch() == Flow::next, "command failed");
    };
    // Reported hit counts alone are insufficient: check where execution actually starts
    // and that its final state equals a full cold read of the same tokens.
    const auto gen = [&](uint64_t id, int n, int expect) {
        sess.first = sess.draft_from = -1;
        sess.draft_keep_live = false;
        std::string line = "GEN 1 ";
        if (id) line += "lora=" + std::to_string(id) + " ";
        uint64_t sum = id;
        for (int i = 1; i <= n; ++i) {
            if (i > 1) line += ',';
            line += std::to_string(i);
            sum = sum * 257 + i;
        }
        command(std::move(line));
        require(sess.first == expect && rt.pp_from == expect, "unexpected prefill position");
        require(sess.draft_from == (lora ? expect : -1), "draft reset must match the LoRA resume only");
        require(sess.draft_keep_live == (lora && expect > 0), "keep_live must hold only on same-generation live reuse");
        require(sess.checksum == sum && sess.held == n, "cold reference mismatch");
    };
    gen(0, 32, 0);
    gen(0, 34, cache ? 32 : 0);
    if (!lora) return;
    gen(1, 36, 0);
    gen(1, 38, cache ? 36 : 0);
    gen(2, 40, 0);
    gen(2, 42, cache ? 40 : 0);
    gen(0, 44, 0);
    gen(1, 46, 0);
    command("LORA UNLOAD 1");
    require(!sess.registered.count(1) && !rt.live_ok, "retired live state");
    sess.registered.insert(3);
    gen(3, 48, 0);
    sess.first = -1;
    command("GEN 1 lora=1 1,2,3");
    require(sess.first == -1, "retired generation bound");
    gen(3, 50, cache ? 48 : 0);
    command("LORA UNLOAD 2");   // detaches the device, but does not own the active history
    gen(3, 52, cache ? 50 : 0);
    command("LORA UNLOAD 3");
    gen(0, 54, 0);
}
// Phase 5 single-active-generation batch variant: the same dispatcher over THREE slots.  BGEN into slot
// b>0 carries the lora key (the solo refusal is lifted); the bind selects engine-wide; the slot's
// conversation is tagged with the request's generation and offered only to that generation; a keyless
// text request while a generation is selected is refused; LORA UNLOAD flushes the retired generation's
// slot conversations (flush_lora_slots).  Same cold-reference discipline as the solo run: execution
// starts where the bookkeeping says and the final state equals a full read of the same tokens.
void run_batch(bool lora, int cache) {
    TestSession::registered = {1, 2};
    TestSession::bound = 0;   // the engine-wide selection starts at base
    program::CommonOptions options;
    options.batch = 3;
    options.max_context = 8192;
    options.spec = 0;
    options.prompt_cache = cache;
    options.lora_root = lora ? "synthetic" : "";
    options.conversation_cache_min_tokens = 128;
    core::ModelFile file;
    Started started;
    started.model = std::make_unique<TestModel>();
    std::vector<TestSession*> slots(3);
    for (int i = 0; i < 3; ++i) {
        auto s = std::make_unique<TestSession>();
        slots[(size_t) i] = s.get();
        started.sessions.push_back(std::move(s));
    }
    std::string err;
    SessionRuntime rt(options, file, err, started);
    rt.text_tokenizer_note = "ids only";
    require(rt.init_before_input() == 0, "batch initialization");
    rt.last_lora_generation = 2;
    const auto command = [&](std::string line) {
        rt.in_lines.push_back(std::move(line));
        require(rt.dispatch() == Flow::next, "command failed");
    };
    const auto prompt = [&](int n) {
        std::string line;
        for (int i = 1; i <= n; ++i) {
            if (i > 1) line += ",";
            line += std::to_string(i);
        }
        return line;
    };
    // A BGEN into slot b: the request's generation key, the ids, and where its session's read starts.
    // The admission leaves the request running in the slot (BADM cont): drive rounds until it ends.
    const auto bgen = [&](int b, uint64_t id, int n, int expect_first) {
        TestSession& s = *slots[(size_t) b];
        s.first = -1;
        std::string line = "BGEN " + std::to_string(b) + " 1 ";
        if (id) line += "lora=" + std::to_string(id) + " ";
        line += prompt(n);
        rt.in_lines.push_back(std::move(line));
        require(rt.dispatch() == Flow::next, "BGEN command failed");
        for (int guard = 0; rt.bs[(size_t) b].active && guard < 200; ++guard)
            require(rt.dispatch() == Flow::next, "slot round failed");
        require(!rt.bs[(size_t) b].active, "the slot's request did not end");
        require(s.first == expect_first, "unexpected slot prefill position");
    };
    // 1. BGEN into slot 1: admitted (the refusal is lifted), cold read.  Keyed only when the root is set -
    // a key without --lora-root is refused by design, so the no-root variant sends the keyless line.
    bgen(1, lora ? 1 : 0, 8, 0);
    if (!lora) return;
    require(slots[1]->bound == 1, "slot 1 must bind the request's generation");
    // 2. The same slot with a DIFFERENT generation: the tagged conversation is dropped cold, not offered.
    // (If the gate failed, the gen-1 conversation would answer as a full hit and the read would not start
    // at 0 - the positions distinguish the two.)
    bgen(1, 2, 8, 0);
    // 3. A keyless text request while generation 2 is bound: served as the base group (generation 0) -
    // admitted and read cold from 0, and the bound generation untouched (cache-select only, no bind).
    bgen(0, 0, 4, 0);
    require(slots[0]->bound == 2, "a keyless base-group request must not rebind the selection");
    // 4. UNLOAD 2: detach, retire, and flush the retired generation's slot conversations.
    command("LORA UNLOAD 2");
    require(!slots[1]->registered.count(2), "generation 2 must be retired");
    require(rt.bs[1].generation == 0 && !rt.bs[1].cached && rt.bs[1].ids.empty(),
            "the retired generation's slot conversation must be flushed");
    // 5. Keyless now works (selection detached to base): slot 1 re-reads cold.
    bgen(1, 0, 8, 0);
    // 6. The gate's crash shape on the stand-in: the slot holds the KEYLESS base-era conversation (generation
    // 0) and a keyed request of a NEW generation (adapter B, generation 3) is placed onto it.  The mismatch
    // drop must fire: its eager kv_trim(0) on the slot's session, the BSlot cleared and its generation reset
    // before the new read starts, and the read cold from 0 - the dropped conversation is not offered.  (The
    // real engine's zero_slot must back the dropped slot's lazy state range again before its memsets: the
    // predicate is session_state_lazy_unmapped, unit-tested in qwen4exp_late_sizes_test.)
    if (lora && cache) {
        require(rt.bs[1].cached && rt.bs[1].generation == 0, "slot 1 must hold the cached keyless conversation");
        slots[1]->registered.insert(3);
        TestSession& s = *slots[1];
        s.first = -1;
        s.trims.clear();
        s.on_first_read = [&] {
            require(rt.bs[1].generation == 0 && !rt.bs[1].cached && rt.bs[1].ids.empty(),
                    "the mismatch drop must clear the BSlot and reset its generation before the new read");
            require(rt.bs[1].req_generation == 3,
                    "the new request's windows carry its own generation, not the dropped conversation's era");
        };
        rt.in_lines.push_back("BGEN 1 1 lora=3 " + prompt(8));
        require(rt.dispatch() == Flow::next, "keyed BGEN onto a keyless cache failed");
        for (int guard = 0; rt.bs[1].active && guard < 200; ++guard)
            require(rt.dispatch() == Flow::next, "slot round failed");
        s.on_first_read = nullptr;
        require(!rt.bs[1].active, "the slot's request did not end");
        require(s.first == 0, "the mismatched conversation must be dropped cold, not offered");
        // The drop trims the slot's KV to zero first (eager, before the cold read); the request's own
        // release_room then trims past its prompt and first window (n + max_window = 8 + 1).
        require(s.trims.size() == 2 && s.trims[0] == 0 && s.trims[1] == 9,
                "the drop must trim the slot's KV to zero first; the request trims past its prompt after");
        require(rt.bs[1].cached && rt.bs[1].generation == 3, "the new conversation is tagged with its generation");
    }
}

// Item 3 (cross-slot prefix sharing under runtime LoRA): the cross-slot source scan is enabled under LoRA,
// gated per source slot by generation - a batch slot's checkpoint is a source only for a request of the
// same generation (bs[slot].generation == request_lora_generation); slot 0 is never a source under LoRA
// in v1.  The base variant is the control: cross-slot sharing is unchanged when lora_root is empty.
// Same discipline as the runs above: execution starts where the bookkeeping says.  The stand-in copies
// cells between its sessions (cells_copy), so a selected source really resumes; the engine drives the
// BYIELD stamping, and the checkpoint chain a real engine's share_chain would leave on a yielded slot is
// seeded here (the stand-in keeps no running state to capture checkpoints from).
void run_batch_cross_slot(bool lora, int cache) {
    TestSession::registered = {1, 2};
    TestSession::bound = 0;   // the engine-wide selection starts at base
    TestSession::cells_copy = true;
    TestSession::yieldable = lora;
    program::CommonOptions options;
    options.batch = 4;
    options.max_context = 8192;
    options.spec = 0;
    options.prompt_cache = cache;
    options.lora_root = lora ? "synthetic" : "";
    options.conversation_cache_min_tokens = 128;
    core::ModelFile file;
    Started started;
    started.model = std::make_unique<TestModel>();
    std::vector<TestSession*> slots(4);
    for (int i = 0; i < 4; ++i) {
        auto s = std::make_unique<TestSession>();
        slots[(size_t) i] = s.get();
        started.sessions.push_back(std::move(s));
    }
    std::string err;
    SessionRuntime rt(options, file, err, started);
    rt.text_tokenizer_note = "ids only";
    require(rt.init_before_input() == 0, "cross-slot initialization");
    rt.last_lora_generation = 2;
    const auto seq = [](int from, int to) {   // the tokens from..to-1
        std::vector<int32_t> v;
        for (int i = from; i < to; ++i) v.push_back(i);
        return v;
    };
    const auto joined = [](const std::vector<int32_t>& v) {
        std::string line;
        for (size_t i = 0; i < v.size(); ++i) {
            if (i) line += ",";
            line += std::to_string(v[i]);
        }
        return line;
    };
    const auto checkpoint = [](const std::vector<int32_t>& ids) {
        ConvCheckpoint c;
        c.source = ConvCheckpoint::kTurnEnd;
        c.ids = ids;
        return c;
    };
    // A BGEN into slot b: the request's generation key (0: keyless), its ids, and where its session's
    // read must start.  The admission leaves the request running in the slot (BADM cont): drive rounds
    // until it ends.
    const auto bgen = [&](int b, uint64_t id, const std::vector<int32_t>& ids, int expect_first) {
        TestSession& s = *slots[(size_t) b];
        s.first = -1;
        std::string line = "BGEN " + std::to_string(b) + " 1 ";
        if (id) line += "lora=" + std::to_string(id) + " ";
        line += joined(ids);
        rt.in_lines.push_back(std::move(line));
        require(rt.dispatch() == Flow::next, "BGEN command failed");
        for (int guard = 0; rt.bs[(size_t) b].active && guard < 200; ++guard)
            require(rt.dispatch() == Flow::next, "slot round failed");
        require(!rt.bs[(size_t) b].active, "the slot's request did not end");
        require(s.first == expect_first, "unexpected slot prefill position");
    };
    if (lora) {
        // 1. BYIELD a batch slot under generation 1: the read gives way (the stand-in's prefill yields
        // cooperatively); the slot keeps the part read, stamped with the request's generation - the
        // stale-after-switch shape's first half.
        const std::vector<int32_t> yielded = seq(1, 401);
        slots[1]->first = -1;
        rt.in_lines.push_back("SGEN 1 8 lora=1 " + joined(yielded));
        rt.in_lines.push_back("BYIELD 1");
        require(rt.dispatch() == Flow::next, "the BYIELD request failed");
        require(slots[1]->first == 0, "the yielded request must read cold");
        require(rt.bs[1].partial && rt.bs[1].cached && !rt.bs[1].active,
                "the yielded read must park in its slot");
        require(rt.bs[1].generation == 1 && rt.bs[1].ids.size() == 200,
                "the parked partial must carry the request's generation and exactly the part read");
        // The chain a real engine's share_chain leaves on the yielded slot: a turn end inside the partial.
        rt.bs[1].checks.push_back(checkpoint(seq(1, 101)));
        // 2. Same generation, another batch slot: slot 2's request sources slot 1's checkpoint - the
        // cross-slot resume the generation gate admits.  Nothing else could be the source: the RAM/disk
        // tiers hold nothing, slot 0 holds no conversation, and the BYIELD'd slot is the only cached one.
        std::vector<int32_t> shared = seq(1, 201);
        const std::vector<int32_t> tail = seq(401, 451);
        shared.insert(shared.end(), tail.begin(), tail.end());
        bgen(2, 1, shared, 100);
        require(rt.bs[2].cached && rt.bs[2].generation == 1, "the resumed conversation keeps its generation");
        // 3. Switch to generation 2: the same prompt, now keyed to the new generation, must NOT source the
        // stale G1 slots - bs[1] (the BYIELD'd partial) and bs[2] both carry generation 1 while the live
        // generation is 1 too: the filter reads bs[slot].generation only (Finding 2), and the G2 request
        // cold-reads.  (Slot 3's conversation, cached at the end of this step, holds no checkpoints - the
        // stand-in captures none - so it cannot be a source either.)
        bgen(3, 2, shared, 0);
        require(rt.bs[3].cached && rt.bs[3].generation == 2, "the switched request's conversation is tagged");
        // 4. Slot-0 exclusion: a slot-0 conversation of the REQUEST's generation is still not offered as a
        // cross-slot source under LoRA in v1.  bs[0] is seeded as a parked slot-0 conversation would leave
        // it; the G2 request in slot 2 cold-reads despite the matching checkpoint (its own slot's G1
        // conversation is dropped first - item 1's mismatch drop).
        rt.bs[0].cached = true;
        rt.bs[0].generation = 2;
        rt.bs[0].ids = seq(1000, 1301);
        rt.bs[0].checks.push_back(checkpoint(seq(1000, 1081)));
        bgen(2, 2, seq(1000, 1251), 0);
        require(rt.bs[2].cached && rt.bs[2].generation == 2, "the exclusion test's conversation is tagged");
    } else {
        // Base-model control: cross-slot sharing is unchanged when lora_root is empty - the gate runs
        // (allow_cached is always true when not scoped) and the filter sees no scope.  The seeded ids stay
        // under conversation_cache_min_tokens, so no park of the outgoing conversation is attempted.
        rt.bs[1].cached = true;
        rt.bs[1].ids = seq(1, 128);
        rt.bs[1].checks.push_back(checkpoint(seq(1, 101)));
        bgen(2, 0, seq(1, 251), 100);   // the batch slot's checkpoint is a source: resume at 100
        require(rt.bs[2].cached && rt.bs[2].generation == 0, "the resumed conversation is tagged base");
        // Slot 0 is a source for the base too - the exclusion is scoped-guarded, not universal.
        rt.bs[0].cached = true;
        rt.bs[0].ids = seq(1000, 1301);
        rt.bs[0].checks.push_back(checkpoint(seq(1000, 1060)));
        bgen(1, 0, seq(1000, 1251), 60);   // slot 0's checkpoint is a source: resume at 60
        require(rt.bs[1].cached && rt.bs[1].generation == 0, "the slot-0 resume is tagged base");
    }
}

// Item 4 (design D3 fallback, user choice): the keep_live predicate's truth table - solo retains, every batch
// engine excludes, and each retention condition gates on its own.  Pinned here (state.hpp's
// keep_live_draft_applies) because the batch harness cannot force a live resume of its own (a finished slot
// conversation below the cache minimum is not offered to the next request), while the solo run's gen()
// assertion above pins the wiring end to end (keep_live =true on its live reuse, batch=1).
void keep_live_predicate() {
    require(keep_live_draft_applies(true, false, -1, true, 8, 1), "solo live same-generation resume retains");
    require(keep_live_draft_applies(true, false, -1, true, 8, 0), "solo batch=0 retains");
    require(!keep_live_draft_applies(true, false, -1, true, 8, 2), "batch engine never retains (D3 fallback)");
    require(!keep_live_draft_applies(true, false, -1, true, 8, 64), "batch engine never retains at any width");
    require(!keep_live_draft_applies(false, false, -1, true, 8, 1), "generation mismatch drops");
    require(!keep_live_draft_applies(true, true, -1, true, 8, 1), "restored incoming drops");
    require(!keep_live_draft_applies(true, false, 0, true, 8, 1), "cross-slot source drops");
    require(!keep_live_draft_applies(true, false, -1, false, 8, 1), "checkpoint (not live) drops");
    require(!keep_live_draft_applies(true, false, -1, true, 0, 1), "cold (resume 0) drops");
}

}  // namespace

int main() {
    run(false, 6);
    run(true, 0);
    run(true, 6);
    run_batch(false, 6);
    run_batch(true, 0);
    run_batch(true, 6);
    run_batch_cross_slot(false, 6);
    run_batch_cross_slot(true, 6);
    keep_live_predicate();
    return 0;
}
