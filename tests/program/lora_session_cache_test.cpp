// The real solo dispatcher, parser, prefix matcher and request loop over a CPU stand-in.
// Its rolling state depends on every processed ID and the selected generation.
#include "session_runtime.hpp"

#include <cstdlib>
#include <memory>
#include <set>
#include <string>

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
    uint64_t owner = 0, checksum = 0;
    int64_t first = -1, held = 0;

    int64_t draft_from = -1;
    bool draft_keep_live = false;
    void begin_lora_draft(int64_t resume, bool keep_live = false) override {
        draft_from = resume;
        draft_keep_live = keep_live;
    }
    bool supports_lora() const override { return true; }
    uint64_t lora_generation() const override { return bound; }
    bool unload_lora(uint64_t generation, std::string&) override { return registered.erase(generation) != 0; }
    bool set_lora(uint64_t generation, std::string&) override {
        if (generation && !registered.count(generation)) return false;
        bound = generation;
        return true;
    }
    Result set_logit_bias(const float*) override { return {}; }
    void read(int64_t at, const int32_t* tokens, int n) {
        if (first < 0) first = at;
        if (!at) { owner = bound; held = 0; checksum = bound; }
        require(at == held, "gap in the live history");
        require(owner == bound, "another generation's state reused");
        for (int i = 0; i < n; ++i) checksum = checksum * 257 + tokens[i];
        held += n;
    }
    Result prefill_chunk(const PrefillRequest& r) override {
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
    // 3. A keyless text request while generation 2 is selected: refused, the slot's state untouched.
    {
        TestSession& s0 = *slots[0];
        s0.first = -1;
        command("BGEN 0 1 " + prompt(4));
        require(s0.first == -1, "keyless request must be refused while a generation is selected");
    }
    // 4. UNLOAD 2: detach, retire, and flush the retired generation's slot conversations.
    command("LORA UNLOAD 2");
    require(!slots[1]->registered.count(2), "generation 2 must be retired");
    require(rt.bs[1].generation == 0 && !rt.bs[1].cached && rt.bs[1].ids.empty(),
            "the retired generation's slot conversation must be flushed");
    // 5. Keyless now works (selection detached to base): slot 1 re-reads cold.
    bgen(1, 0, 8, 0);
}

}  // namespace

int main() {
    run(false, 6);
    run(true, 0);
    run(true, 6);
    run_batch(false, 6);
    run_batch(true, 0);
    run_batch(true, 6);
    return 0;
}
