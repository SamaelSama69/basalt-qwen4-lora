// tests/models/qwen4exp/lora_spec_policy_test.cpp - the batch-LoRA spec policy guard (item-4 D1): under
// serve + --lora-root + batch > 1, MTP/lookup configurations are zeroed to one-token windows (Phase 5 policy 2)
// while a DFlash2-driven spec survives (its rings/floors/batch paths are per-session and LoRA-unaware).
// Host-only: no engine, no GPU.
#include "models/qwen4exp/cli/options.hpp"

#include "basalt/models/qwen4exp/options.hpp"

#include <cstdio>

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++fails;
    }
}

using basalt::models::qwen4exp::Options;
namespace cli = basalt::models::qwen4exp::cli;

// A LoRA batch serve start carrying the given drafter fields. suffix_draft is off in every case: the lookup bonus
// would otherwise move the width (lookup_window, options.cpp:189-194) and mask the guard's effect.
Options base(bool dflash2, bool mtp, int spec) {
    Options o;
    o.serve = true;
    o.lora_root = "/tmp/adapters";
    o.batch = 4;
    o.spec = spec;
    o.spec_given = true;
    o.suffix_draft = 0;
    o.mtp_max_t = 0;
    if (dflash2) o.dflash2 = "pack";
    if (mtp) o.mtp = "pack";
    return o;
}
}  // namespace

int main() {
    // 1. DFlash2 + batch + LoRA: the spec survives, the drafter config stands, no one-token normalization.
    {
        Options o = base(true, false, 8);
        const bool no_spec = cli::normalize_speculation_options(o);
        check(!no_spec, "dflash2+batch+LoRA: not one-token windows");
        check(o.spec == 8, "dflash2+batch+LoRA: spec kept");
        check(!o.dflash2.empty(), "dflash2+batch+LoRA: drafter config kept");
    }
    // 2. MTP + batch + LoRA: the v1 zeroing (one-token windows, configs cleared).
    {
        Options o = base(false, true, 8);
        const bool no_spec = cli::normalize_speculation_options(o);
        check(no_spec, "mtp+batch+LoRA: one-token windows");
        check(o.spec == 1, "mtp+batch+LoRA: spec normalized to 1");
        check(o.mtp.empty(), "mtp+batch+LoRA: mtp config cleared");
        check(o.suffix_draft == 0, "mtp+batch+LoRA: suffix draft off");
    }
    // 3. No drafter (lookup) + batch + LoRA: the v1 zeroing.
    {
        Options o = base(false, false, 8);
        const bool no_spec = cli::normalize_speculation_options(o);
        check(no_spec && o.spec == 1, "no-drafter+batch+LoRA: zeroed to one-token windows");
    }
    // 4. dmtp + batch + LoRA: dmtp never sets o.dflash2 (engine_run.cpp:114-127), so the guard zeroes it.
    {
        Options o = base(false, false, 8);
        o.dmtp = "pack";
        o.mtp = "pack";
        const bool no_spec = cli::normalize_speculation_options(o);
        check(no_spec && o.spec == 1 && o.dflash2.empty() && o.mtp.empty(),
              "dmtp+batch+LoRA: zeroed (dflash2 never set for dmtp)");
    }
    // 5. Solo LoRA (batch 1): untouched - the guard needs batch > 1.
    {
        Options o = base(true, false, 8);
        o.batch = 1;
        const bool no_spec = cli::normalize_speculation_options(o);
        check(!no_spec && o.spec == 8 && !o.dflash2.empty(), "solo+LoRA+dflash2: untouched");
    }
    // 6. Batch, no LoRA: untouched.
    {
        Options o = base(true, false, 8);
        o.lora_root.clear();
        const bool no_spec = cli::normalize_speculation_options(o);
        check(!no_spec && o.spec == 8, "batch+no-LoRA+dflash2: untouched");
    }
    // 7. dflash2 + batch + LoRA + spec 1: the guard lets it pass, but spec < 2 is one-token windows anyway -
    // the no_spec block clears the drafter (spec 1 asks for no speculation).
    {
        Options o = base(true, false, 1);
        const bool no_spec = cli::normalize_speculation_options(o);
        check(no_spec && o.spec == 1 && o.dflash2.empty(), "dflash2+spec1+batch+LoRA: one-token windows, drafter cleared");
    }
    // 8. dflash2 + batch + LoRA + spec 0: explicit no-speculation - the no_spec block clears the drafter.
    {
        Options o = base(true, false, 0);
        const bool no_spec = cli::normalize_speculation_options(o);
        check(no_spec && o.spec == 1 && o.dflash2.empty(), "dflash2+spec0+batch+LoRA: one-token windows");
    }
    std::printf(fails == 0 ? "lora_spec_policy_test: ok\n" : "lora_spec_policy_test: %d failures\n", fails);
    return fails == 0 ? 0 : 1;
}