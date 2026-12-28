#include "bank.hpp"

#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <exception>
#include <utility>

namespace basalt::models::qwen4exp::lora {

namespace {
bool routed_layer(int layer) {
    const auto& lay = kernels::cpu::expert_layout();
    if (!lay.native || lay.n_expert != RoutedTable::experts || layer < 0 ||
        (size_t) layer >= lay.fmt.size() || (size_t) layer >= lay.bytes.size() || lay.has_per_expert(layer)) return false;
    const auto& f = lay.fmt[(size_t) layer];
    if (f.n_embd != kA3b.embd || f.n_ff != kA3b.ff || f.n_ffk != f.n_ff ||
        f.gu_type != f.up_type || f.gu_type != f.d_type || lay.blob_bytes(layer) != f.bytes) return false;
    // Match Verifier::tile_format, including the NVFP4 scale tail and the exact unpadded MXFP8 blob.
    // On A3B both widths are whole blocks (64 values in 36 bytes, or 128 in 132).
    constexpr size_t elements = 3ull * kA3b.embd * kA3b.ff;
    return (f.gu_type == GGML_TYPE_NVFP4 && f.tail == kernels::cpu::kNvfp4Tail &&
            f.bytes == elements / 64 * 36 + kernels::cpu::kNvfp4Tail) ||
           (f.gu_type == GGML_TYPE_MXFP8 && f.tail == 0 && f.bytes == elements / 128 * 132);
}
}  // namespace

bool Bank::init(core::ModelGeometry& g, std::string& err, bool allow_routed, int ordinary_mib) {
    const auto reserve = ordinary_bytes(ordinary_mib);
    if (reserve > Device::max_bytes()) {
        err = "LoRA ordinary VRAM reserve exceeds the supported size";
        return false;
    }
    if (!device_.init(g, err, reserve)) return false;
    allow_routed_ = allow_routed;
    basalt::log::info("basalt lora", "reserved %zu B of VRAM (including %zu B descriptors and workspace); "
                      "pageable factors up to %zu B, mapped factors up to %zu B on demand",
                      device_.capacity_ + Device::overhead(), Device::overhead(), kHostBytes, Device::kRoutedBytes);
    return true;
}

bool Bank::load(std::uint64_t generation, const std::string& dir, std::string& err) {
    if (generation == 0 || entries_.contains(generation)) {
        err = "LoRA generation is reserved or already loaded";
        return false;
    }
    if (entries_.size() == kAdapters) {
        err = "LoRA registry is full (maximum 8 generations)";
        return false;
    }
    std::size_t ordinary = 0, routed = 0;
    try {
        bool known = false;
        const uint64_t room = platform::ram_budget(&known, false);
        if (known && room <= kImportSlack) {
            err = "LoRA import would cross the system RAM reserve";
            return false;
        }
        const auto limit = std::min<uint64_t>(kHostBytes - host_bytes_, known ? room - kImportSlack : kHostBytes);
        Adapter adapter;
        if (!load_peft(dir, adapter, err, (std::size_t) limit)) return false;
        ordinary = Device::bytes(adapter);
        routed = Device::routed_bytes(adapter);
        if (ordinary > device_.capacity_) {
            err = "LoRA ordinary factors need " + std::to_string(ordinary) + " bytes; reserved " +
                  std::to_string(device_.capacity_) + " bytes";
            if (ordinary <= Device::max_bytes())
                err += "; restart with --lora-vram-mib " + std::to_string((ordinary + (1u << 20) - 1) >> 20) + " or more";
            else
                err += "; exceeds the maximum of " + std::to_string(Device::max_bytes()) + " bytes";
            return false;
        }
        if (ordinary + routed == 0 || ordinary + routed > limit) {
            err = "LoRA exceeds the total host factor budget";
            return false;
        }
        if (routed > Device::kRoutedBytes) {
            err = "LoRA routed factors need " + std::to_string(routed) + " bytes; mapped host window holds " +
                  std::to_string(Device::kRoutedBytes);
            return false;
        }
        if (routed && !allow_routed_) {
            err = "routed LoRA needs the expert pool; remove --no-pool";
            return false;
        }
        for (const auto& p : adapter.projections) {
            if (p.target == Target::ExpertDown && !routed_layer(p.layer)) {
                err = "routed LoRA needs uniform native NVFP4 or MXFP8 experts on layer " + std::to_string(p.layer);
                return false;
            }
        }
        if (routed && !routed_count_) {
            // The import is already resident. Charge the one additional copy for the shared active window.
            const uint64_t available = platform::ram_budget(&known, true);
            if (known && available < Device::kRoutedBytes + core::pin_tracking_bytes(Device::kRoutedBytes)) {
                err = "insufficient pinnable RAM for the LoRA expert window above the system reserve";
                return false;
            }
            uint64_t allowance = 0;
            std::string why;
            if (core::host_pin_budget(allowance, why) && allowance < Device::kRoutedBytes) {
                err = "insufficient driver pin budget for the LoRA expert window: " + why;
                return false;
            }
            if (!device_.reserve_routed(err)) return false;
        }
        entries_.emplace(generation, Entry{std::move(adapter), ordinary + routed, routed != 0});
        host_bytes_ += ordinary + routed;
        if (routed) ++routed_count_;
        // Ordinary factors are co-resident from load (their own arena, uploaded once); a routed
        // generation binds at activate (the mapped host window is single - at most one routed active).
        if (!routed && !device_.bind_gen(generation, &entries_.at(generation).adapter, err)) {
            // This generation is ordinary: it never incremented routed_count_ and never reserved the
            // mapped window, so the rollback must not touch either (a routed generation's window is
            // someone else's to release).
            entries_.erase(generation);
            host_bytes_ -= ordinary + routed;
            return false;
        }
    } catch (const std::exception& e) {
        std::string ignored;
        if (!routed_count_) (void) device_.release_routed(ignored);
        err = std::string("cannot load LoRA: ") + e.what();
        return false;
    }
    basalt::log::info("basalt lora", "generation %llu: %zu B ordinary, %zu B routed; registry %zu B pageable, "
                      "%zu B mapped window", (unsigned long long) generation, ordinary, routed, host_bytes_,
                      routed_count_ ? Device::kRoutedBytes : 0);
    return true;
}

bool Bank::unload(std::uint64_t generation, std::string& err) {
    const auto it = entries_.find(generation);
    if (it == entries_.end()) {
        err = "LoRA generation is not loaded";
        return false;
    }
    if (!selected_ || *selected_ == generation) {
        err = "cannot unload a bound LoRA generation";
        return false;
    }
    if (is_active(generation)) {
        err = "cannot unload an active LoRA generation";
        return false;
    }
    if (it->second.routed) {
        if (routed_count_ == 1 && !device_.release_routed(err)) return false;
        --routed_count_;
    }
    host_bytes_ -= it->second.bytes;
    entries_.erase(it);
    // Free the generation's device arena + table (a routed generation that never activated
    // was never bind_gen'd; unload_gen on an unknown generation is a no-op).
    if (!device_.unload_gen(generation, err)) return false;
    return true;
}

bool Bank::is_active(std::uint64_t generation) const {
    for (std::uint64_t g : active_) if (g == generation) return true;
    return false;
}

bool Bank::activate(std::uint64_t generation, std::string& err) {
    const auto it = entries_.find(generation);
    if (it == entries_.end()) {
        err = "LoRA generation is not loaded";
        return false;
    }
    if (it->second.routed) {
        // v1: the mapped host window is single AND a routed generation runs alone - no other
        // generation (routed or QSA) co-selects with it.
        for (std::uint64_t other : active_)
            if (other != generation && entries_.count(other)) {
                err = "routed LoRA adapters are one at a time and run alone (generation " +
                      std::to_string(other) + " is active)";
                return false;
            }
    } else {
        for (std::uint64_t other : active_)
            if (other != generation && entries_.count(other) && entries_.at(other).routed) {
                err = "a routed LoRA adapter is active (generation " + std::to_string(other) +
                      "); QSA adapters cannot co-select with it";
                return false;
            }
    }
    if (!device_.bind_gen(generation, &it->second.adapter, err)) return false;
    if (!is_active(generation)) active_.push_back(generation);
    return true;
}

bool Bank::deactivate(std::uint64_t generation, std::string& err) {
    const auto it = std::find(active_.begin(), active_.end(), generation);
    if (it == active_.end()) return true;   // idempotent
    // unload_gen refuses a published generation; at a command boundary (between requests) the base
    // table is a safe publish-first.
    if (device_.published() == generation && !device_.publish(0, nullptr, err)) return false;
    if (!device_.unload_gen(generation, err)) return false;
    active_.erase(it);
    return true;
}

bool Bank::select(std::uint64_t generation, std::string& err) {
    const Adapter* adapter = nullptr;
    if (generation != 0) {
        const auto it = entries_.find(generation);
        if (it == entries_.end()) {
            err = "LoRA generation is not loaded";
            return false;
        }
        adapter = &it->second.adapter;
    }
    if (selected_ && *selected_ == generation) return true;
    const auto previous = selected_;
    selected_.reset();
    if (!device_.bind(adapter, err)) {
        // A failed copy can leave the in-place arena partially overwritten. Restore the entire old
        // generation from its immutable host entry, or leave no selection valid until a complete rebind.
        if (previous) {
            const Adapter* old = *previous ? &entries_.at(*previous).adapter : nullptr;
            std::string rollback;
            if (device_.ready_ || device_.bind(old, rollback)) selected_ = previous;
            else err += "; previous generation could not be restored: " + rollback;
        }
        return false;
    }
    selected_ = generation;
    return true;
}

}  // namespace basalt::models::qwen4exp::lora
