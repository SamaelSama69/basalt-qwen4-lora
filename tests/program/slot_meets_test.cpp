// tests/program/slot_meets_test.cpp - Runtime::slot_meets and SlotMeet::turn (CPU only):
// a text prompt that keeps the latest kTurnEnd checkpoint below what a slot holds marks :turn;
// media prompts, full matches, root-only matches and checkpoints past the match do not.  A stride counts only
// where no other slot can take it.
#include "prompt_parts.hpp"
#include "state.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::program::serve;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

struct FakeSession final : basalt::model::ModelSession {
    basalt::model::Result decode_window(const basalt::model::DecodeRequest&) override { return {}; }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest&) override { return {}; }
};

struct TestRuntime final : Runtime {
    FakeSession sess{};

    TestRuntime(basalt::program::CommonOptions& opts, basalt::core::ModelFile& mf,
                std::string& err_s, const int64_t& nv,
                std::optional<basalt::program::grammar::PackVocab>& pv)
        : Runtime(opts, mf, err_s, nv, pv) {}
    int init_before_input() override { return 0; }
    int init_after_input() override { return 0; }
    void print_info() override {}
    bool next_batch_window() override { return false; }
    bool vram_command(const std::string&, std::string&, bool, std::string*) override { return false; }
    void sleep_command(bool, std::string&, std::string&) override {}
    Flow run_request() override { return Flow::quit; }
    bool park_current(size_t, int64_t) override { return false; }
    bool copy_from_slot(int, const ConvCheckpoint*, std::string&) override { return false; }
    int64_t slot_context(int) const override { return 4096; }
    bool copy_to_slot(int, const std::vector<int32_t>&, std::string&) override { return false; }
    bool slot0_solo() const override { return false; }
    void enc_command(const std::string&) override {}
    size_t spill_to_disk(bool, size_t) override { return 0; }
    bool park_idle_engine(std::string&) override { return false; }
    int64_t disk_min_tokens() const override { return 0; }
    basalt::model::ModelSession& slot_session(int) override { return sess; }
};

ConvCheckpoint make_cp(ConvCheckpoint::Source src, std::vector<int32_t> ids) {
    ConvCheckpoint c;
    c.source = src;
    c.ids = std::move(ids);
    return c;
}

void test_slot_meets_turn() {
    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    rt.bs.resize(3);

    // Slot 0: holds 6 tokens, root=2, latest turn=4
    rt.bs[0].cached = true;
    rt.bs[0].ids = {1, 2, 3, 4, 5, 6};
    rt.bs[0].checks = {
        make_cp(ConvCheckpoint::kRoot, {1, 2}),
        make_cp(ConvCheckpoint::kTurnEnd, {1, 2, 3, 4}),
    };

    // Slot 1: holds 6 tokens, root=2, turn=4, plus a periodic checkpoint at 5 past match
    rt.bs[1].cached = true;
    rt.bs[1].ids = {1, 2, 3, 4, 5, 6};
    rt.bs[1].checks = {
        make_cp(ConvCheckpoint::kRoot, {1, 2}),
        make_cp(ConvCheckpoint::kTurnEnd, {1, 2, 3, 4}),
        make_cp(ConvCheckpoint::kPeriodic, {1, 2, 3, 4, 5}),
    };

    // Slot 2: holds 6 tokens, root=2 only (no turn checkpoint)
    rt.bs[2].cached = true;
    rt.bs[2].ids = {1, 2, 3, 4, 5, 6};
    rt.bs[2].checks = {
        make_cp(ConvCheckpoint::kRoot, {1, 2}),
    };

    // 1. Text prompt continuing from turn checkpoint (4 < 6): only slot 0 gets turn=true
    auto m = rt.slot_meets({1, 2, 3, 4, 9}, /*media=*/false, /*gen=*/0);
    CHECK(m.size() == 3);
    CHECK(m[0].match == 4 && m[0].held == 6 && m[0].turn);
    CHECK(m[1].match == 4 && m[1].held == 6 && !m[1].turn);
    CHECK(m[2].match == 2 && m[2].held == 6 && !m[2].turn);

    // 2. Media prompt with the same prefix: turn must stay false
    auto mm = rt.slot_meets({1, 2, 3, 4, 9}, /*media=*/true, /*gen=*/0);
    CHECK(mm[0].match == 4 && mm[0].held == 6 && !mm[0].turn);

    // 3. Root-only match (2 < 4): turn must stay false
    auto mr = rt.slot_meets({1, 2, 9}, /*media=*/false, /*gen=*/0);
    CHECK(mr[0].match == 2 && mr[0].held == 6 && !mr[0].turn);

    // 4. Full match (match == held == 6): turn is false (already a full cover)
    auto mf = rt.slot_meets({1, 2, 3, 4, 5, 6, 9}, /*media=*/false, /*gen=*/0);
    CHECK(mf[0].match == 6 && mf[0].held == 6 && !mf[0].turn);
}

// Another version of a long message parts from the held one past a stride.  Where another slot can take the start, the
// slot covers none of it, so the pick leaves the held version in place; else the slot itself goes on from the stride.
void test_slot_meets_stride() {
    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    const auto hold = [](auto& sl) {
        sl.cached = true;
        sl.ids = {1, 2, 3, 4, 5, 6, 7};
        sl.checks = {make_cp(ConvCheckpoint::kRoot, {1, 2}), make_cp(ConvCheckpoint::kPeriodic, {1, 2, 3, 4}),
                     make_cp(ConvCheckpoint::kTurnEnd, {1, 2, 3, 4, 5, 6})};
    };
    const std::vector<int32_t> other{1, 2, 3, 4, 8, 9}, first{1, 2, 3, 4, 5, 6, 7, 8};
    rt.bs.resize(2);
    hold(rt.bs[0]);
    auto m = rt.slot_meets(other, /*media=*/false, /*gen=*/0);
    CHECK(m[0].match == 2 && m[0].held == 7 && !m[0].turn);   // the shared system prompt only
    CHECK(m[1].match == 0 && m[1].held == 0);
    m = rt.slot_meets(first, /*media=*/false, /*gen=*/0);
    CHECK(m[0].match == 7);   // back to the first version: its own slot, whole

    TestRuntime one(opts, model_file, err_s, nv, pv);
    one.bs.resize(1);
    hold(one.bs[0]);
    m = one.slot_meets(other, /*media=*/false, /*gen=*/0);
    CHECK(m[0].match == 4 && !m[0].turn);
}

// Item 2: the generation filter - a slot whose idle conversation is tagged for a DIFFERENT LoRA
// generation is never offered a match (match 0, turn false), but `held` stays the honest idle-conversation
// size so the caller's slot_held correction still works. The matching generation sees the normal match.
void test_slot_meets_generation() {
    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    rt.bs.resize(2);
    // Two slots hold the same conversation shape, tagged with different generations.
    for (int b = 0; b < 2; ++b) {
        rt.bs[b].cached = true;
        rt.bs[b].generation = (uint64_t) (b + 1);   // slot 0 -> gen 1, slot 1 -> gen 2
        rt.bs[b].ids = {1, 2, 3, 4, 5, 6};
        rt.bs[b].checks = {make_cp(ConvCheckpoint::kRoot, {1, 2}),
                           make_cp(ConvCheckpoint::kTurnEnd, {1, 2, 3, 4})};
    }
    // gen-1 request: slot 0 (gen 1) takes the normal turn match; slot 1 (gen 2) is filtered out.
    auto m = rt.slot_meets({1, 2, 3, 4, 9}, /*media=*/false, /*gen=*/1);
    CHECK(m[0].match == 4 && m[0].held == 6 && m[0].turn);
    CHECK(m[1].match == 0 && m[1].held == 6 && !m[1].turn);
    // gen-2 request: the mirror.
    auto m2 = rt.slot_meets({1, 2, 3, 4, 9}, /*media=*/false, /*gen=*/2);
    CHECK(m2[0].match == 0 && m2[0].held == 6 && !m2[0].turn);
    CHECK(m2[1].match == 4 && m2[1].held == 6 && m2[1].turn);
}

// Item 3: the cross-slot scan's generation gate - slot_start (prompt_parts.hpp) with the restore path's
// eligible filter (request_restore.cpp) mirrored here: under scope (runtime LoRA) a cross-slot source is
// a batch slot (b != 0) tagged with the request's generation (bs[slot].generation) only; slot 0 (the solo
// session) is excluded in v1; the base (unscoped) sees no filter.  The stand-in prompt always matches.
// The real-engine coverage of the same filter is lora_session_cache_test.cpp.
void test_slot_start_generation_gate() {
    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    rt.bs.resize(3);
    const std::vector<int32_t> prompt{1, 2, 3, 4, 9};
    // Slot 0: the solo session's conversation, tagged with the request's generation (1), the longest checkpoint.
    rt.bs[0].cached = true;
    rt.bs[0].generation = 1;
    rt.bs[0].ids = {1, 2, 3, 4, 5, 6};
    rt.bs[0].checks = {make_cp(ConvCheckpoint::kRoot, {1, 2, 3, 4})};
    // Slot 1: a batch slot tagged generation 1 - the BYIELD'd stale-after-switch shape (a partial read
    // parked under G1, its chain what share_chain left).
    rt.bs[1].cached = true;
    rt.bs[1].partial = true;
    rt.bs[1].generation = 1;
    rt.bs[1].ids = {1, 2, 3, 4, 5};
    rt.bs[1].checks = {make_cp(ConvCheckpoint::kTurnEnd, {1, 2, 3})};
    // Slot 2: a batch slot tagged generation 2.
    rt.bs[2].cached = true;
    rt.bs[2].generation = 2;
    rt.bs[2].ids = {1, 2, 3, 4, 5, 6};
    rt.bs[2].checks = {make_cp(ConvCheckpoint::kTurnEnd, {1, 2, 3})};
    // The restore path's eligible filter (request_restore.cpp), mirrored: the scoped guards are item 3's.
    const auto eligible = [&](bool scoped, uint64_t request_gen) {
        // scoped/request_gen are the factory's by-value parameters: capture them BY VALUE (the inner [&]
        // would capture them by reference and dangle the instant the factory returns - UB). rt/prompt live
        // in the test frame, so capture them by reference explicitly.
        return [scoped, request_gen, &rt, &prompt](int slot, const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs) {
            (void) imgs;
            if (scoped && slot == 0) return false;
            if (scoped && rt.bs[(size_t) slot].generation != request_gen) return false;
            return ids.size() <= prompt.size() && std::equal(ids.begin(), ids.end(), prompt.begin());
        };
    };
    // A generation-1 request - the stale shape's first half: slot 1 (the BYIELD'd G1 slot) is the source
    // at its checkpoint; slot 0's LONGER checkpoint is not offered (slot 0 is excluded in v1), and slot 2
    // (generation 2) is refused.
    auto from = slot_start(rt.bs, -1, true, 0, false, eligible(true, 1));
    CHECK(from.slot == 1 && from.tokens == 3 && from.at != nullptr && from.at->ids.size() == 3);
    CHECK(from.chain == &rt.bs[1].checks);
    // The generation-2 request after the switch: the stale G1 slot (1) is refused - the live generation
    // being 1 does not admit it (the filter reads the slot's tag only, Finding 2) - and so is slot 0;
    // slot 2 (generation 2) is the source.
    from = slot_start(rt.bs, -1, true, 0, false, eligible(true, 2));
    CHECK(from.slot == 2 && from.tokens == 3 && from.at != nullptr);
    // The base-model control (unscoped): no filter - the longest matching checkpoint wins across every
    // slot, slot 0 included: cross-slot sharing is unchanged when lora_root is empty.
    from = slot_start(rt.bs, -1, true, 0, false, eligible(false, 0));
    CHECK(from.slot == 0 && from.tokens == 4 && from.at != nullptr);
}

// The strides are what the pool gives up, a park sets aside and a yield moves, and nothing goes while a write reads the chains.
void test_stride_room() {
    basalt::program::CommonOptions opts{};
    opts.prompt_cache = 2;
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    const auto state = [](ConvCheckpoint c) {
        c.state_a.resize(100);
        return c;
    };
    rt.bs.resize(1);
    rt.check_pool = 2;
    rt.check_bytes = 100;
    rt.checks = {state(make_cp(ConvCheckpoint::kRoot, {1})), state(make_cp(ConvCheckpoint::kPeriodic, {1, 2})),
                 state(make_cp(ConvCheckpoint::kPeriodic, {1, 2, 3})), state(make_cp(ConvCheckpoint::kTurnEnd, {1, 2, 3, 4}))};
    std::vector<ConvCheckpoint> chain = rt.checks;
    rt.checks_read = true;
    rt.trim_check_pool();
    CHECK(rt.checks.size() == 4);
    rt.checks_read = false;
    rt.trim_check_pool(/*strides_only=*/true);
    CHECK(rt.checks.size() == 2 && rt.checks[0].ids.size() == 1 && rt.checks[1].ids.size() == 4);
    rt.check_pool = 1;
    rt.trim_check_pool(/*strides_only=*/true);
    CHECK(rt.checks.size() == 2);   // a copy costs no root or turn end

    using basalt::program::serve::share_chain;
    using basalt::program::serve::StridesAside;
    const auto lens = [](const std::vector<ConvCheckpoint>& v) {
        std::vector<size_t> n;
        for (const ConvCheckpoint& c : v) n.push_back(c.ids.size());
        return n;
    };
    using L = std::vector<size_t>;
    const uint8_t* stride = chain[1].state_a.data();
    {
        StridesAside<ConvCheckpoint> aside(chain);
        CHECK(lens(chain) == L({1, 4}) && aside.bytes() >= 200);
    }
    CHECK(lens(chain) == L({1, 2, 3, 4}));   // a park without room for them costs the chain nothing
    std::vector<ConvCheckpoint> slot = share_chain(chain);
    CHECK(lens(slot) == L({1, 2, 3, 4}) && lens(chain) == L({1, 4}));
    CHECK(slot[1].state_a.data() == stride);   // moved: a read that gives way holds no stride twice
}

}  // namespace

/// A trim while write_beside reads the checkpoints where they lie waits until the write is over.
void test_trim_waits_for_read() {
    basalt::program::CommonOptions opts{};
    opts.prompt_cache = 2;
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    const auto state = [](ConvCheckpoint c) {
        c.state_a.resize(100);
        return c;
    };
    rt.bs.resize(1);
    rt.check_pool = 2;
    rt.check_bytes = 100;
    rt.checks = {state(make_cp(ConvCheckpoint::kRoot, {1})), state(make_cp(ConvCheckpoint::kTurnEnd, {1, 2})),
                 state(make_cp(ConvCheckpoint::kTurnEnd, {1, 2, 3}))};
    for (size_t i = 0; i < rt.checks.size(); ++i) rt.checks[i].used = i + 1;
    const ConvCheckpoint* first = rt.checks.data();
    rt.checks_read = true;
    rt.trim_check_pool();
    CHECK(rt.checks.size() == 3 && rt.checks.data() == first);
    rt.checks_read = false;
    rt.trim_check_pool();
    CHECK(rt.checks.size() == 2);
}

int main() {
    test_slot_meets_turn();
    test_slot_meets_stride();
    test_slot_meets_generation();
    test_slot_start_generation_gate();
    test_stride_room();
    test_trim_waits_for_read();
    if (g_fail) return 1;
    std::printf("slot_meets_test: ok\n");
    return 0;
}
