#pragma once

#include "basalt/core/ram_load.hpp"
#include "basalt/models/qwen4exp/kernels/lora.hpp"
#include "basalt/models/qwen4exp/lora/peft.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::lora {

// Owned by one startup and called by its single-slot serving thread after the previous request has drained.
class Bank {
public:
    // The dry run and the live arena share this budget, excluding descriptor and workspace overhead.
    static std::size_t ordinary_bytes(int mib) {
        return mib ? (std::size_t) mib << 20 : Device::max_bytes();
    }
    bool init(core::ModelGeometry& g, std::string& err, bool allow_routed = true, int ordinary_mib = 0);
    bool load(std::uint64_t generation, const std::string& dir, std::string& err);
    bool unload(std::uint64_t generation, std::string& err);
    bool select(std::uint64_t generation, std::string& err);
    // Item 5 multi-select: the ACTIVE set - the generations the engine may publish to a window.
    // activate() is idempotent (ordinary factors are resident from load; a routed generation binds
    // here - the mapped host window is single, so at most one routed generation is active).
    // deactivate() frees the generation's device state (the engine publishes another first).
    // The legacy single-select API (select/selected/unload) is unchanged.
    bool activate(std::uint64_t generation, std::string& err);
    bool deactivate(std::uint64_t generation, std::string& err);
    bool is_active(std::uint64_t generation) const;
    bool is_loaded(std::uint64_t generation) const { return entries_.count(generation) != 0; }
    const std::vector<std::uint64_t>& active_set() const { return active_; }
    /// The generation currently bound engine-wide (0 = base). Request binds validate against this under
    /// single-active-generation batch mode: a same-generation select is a no-op (safe mid-batch), any
    /// other transition rewrites the shared descriptor arena and must not race an in-flight replay.
    std::uint64_t selected() const { return selected_.value_or(0); }

    // Keep room for the incoming generation alongside live ones. Only the mapped window is pinned.
    static uint64_t host_headroom() {
        return kHostBytes + kImportSlack + Device::kRoutedBytes + core::pin_tracking_bytes(Device::kRoutedBytes);
    }
    // The CUDA arena is committed before the cache is sized. The later mapping may still need page tables.
    static uint64_t late_vram() {
        constexpr uint64_t page = 2ull << 20;
        return (core::pin_mapping_bytes(Device::kRoutedBytes) + page - 1) / page * page;
    }

private:
    static constexpr std::size_t kHostBytes = 512u << 20;
    static constexpr std::size_t kImportSlack = 64u << 20;   // bounded JSON trees, conversion tile and container overhead
    static constexpr std::size_t kAdapters = 8;
    Device device_;
    struct Entry {
        Adapter adapter;
        std::size_t bytes;
        bool routed;
    };
    std::map<std::uint64_t, Entry> entries_;
    std::vector<std::uint64_t> active_;   // item 5: the generations the engine may publish (ordered)
    std::size_t host_bytes_ = 0;
    std::size_t routed_count_ = 0;
    bool allow_routed_ = false;
    std::optional<std::uint64_t> selected_{0};
};

}  // namespace basalt::models::qwen4exp::lora
