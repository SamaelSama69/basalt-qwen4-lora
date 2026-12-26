// Qwen4 LoRA: the engine's adapter state. Device memory is separate from the packed base weights.
// Single-select engines bind one adapter (bind); multi-select engines (item 5) co-reside several
// generations' factors and publish the one a window needs (bind_gen + publish).
#pragma once

#include "basalt/models/qwen4exp/lora/peft.hpp"
#include "basalt/models/qwen4exp/lora/routed.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace basalt::core { struct ModelGeometry; }

namespace basalt::models::qwen4exp::lora {

struct Slot;
struct DeviceGeneration;   // one co-resident adapter's factor arena + descriptor table (defined in lora.cu)

class Device {
public:
    Device();   // defined in lora.cu: an in-class `= default` would instantiate the generation
                // vector's destructor (exception cleanup) in every TU, where DeviceGeneration is incomplete
    ~Device();
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    static size_t bytes(const Adapter& adapter);   // ordinary factors, copied to the device
    static size_t routed_bytes(const Adapter& adapter);
    static constexpr size_t kRoutedBytes = 160u << 20;   // one mapped host window, only with routed adapters
    static size_t max_bytes();
    static size_t overhead();

    // On the model's CUDA device, before copying g or capturing any graphs. A zero reserve takes max_bytes().
    bool init(core::ModelGeometry& g, std::string& err, size_t reserve_bytes = 0);
    // Only at a serialized request boundary. Flush all prefix/session state when switching. nullptr selects the base.
    // If upload fails the caller must not run a graph until a successful rebind.
    // The single-select path: upload + publish + full device joins (today's semantics, byte-for-byte).
    bool bind(const Adapter* adapter, std::string& err);

    // ---- Multi-generation serving (item 5).  bind_gen uploads `adapter`'s factors into `gen`'s own
    // arena (allocated on first use, capacity_ bytes each - MiB-scale for QSA-only adapters) and its
    // device table copy; it does NOT publish.  publish switches the STABLE published table (the one
    // captured graphs read at replay) to `gen`'s - a small stream-ordered device-to-device copy plus
    // the host-side rank/routed state, NO device syncs, and a no-op when `gen` is already published.
    // unload_gen frees the generation's arena and table.  publish(0) publishes the empty base table.
    // A single-select engine keeps using bind(); the multi-select engine uses these (bank policy).
    // v1 constraint: at most one ROUTED generation at a time (the mapped host window is single);
    // the bank enforces it - a routed adapter co-selected with another refuses here by name.
    bool bind_gen(uint64_t gen, const Adapter* adapter, std::string& err);
    bool publish(uint64_t gen, void* stream, std::string& err);
    bool unload_gen(uint64_t gen, std::string& err);
    uint64_t published() const { return published_; }
    bool has_gen(uint64_t gen) const;
    size_t generation_count() const { return gens_.size(); }   // bound generations (item 5 multi-select)

    // Graphs keep a stable device descriptor even when no adapter is selected. Only eager
    // execution can skip a layer on the host's current rank.
    const RoutedSlot* routed_slot(int64_t layer) const;
    bool routed_active(int64_t layer) const {
        return ready_ && layer >= 0 && layer < RoutedTable::layers && routed_host_.slots[layer].rank > 0;
    }
    const RoutedTable& routed_host() const { return routed_host_; }

    // Eager execution can skip producing the projection input for a missing slot. Graphs must always keep it.
    bool may_add(int64_t layer, Target target, void* stream) const;

    // y += scale * B * (A * x), contiguous rows. X is FP32 or FP16 bits; Y is FP32 or BF16 bits.
    // The Q, K and V streams may overlap; repeated calls for the same target must be ordered.
    template <class X, class Y>
    bool add(int64_t layer, Target target, const X* x, Y* y, int64_t rows, void* stream, std::string& err) const;

private:
    friend class Bank;
    bool reserve_routed(std::string& err);
    bool release_routed(std::string& err);
    DeviceGeneration* find_gen(uint64_t gen);
    DeviceGeneration* get_gen(uint64_t gen);
    float* mapped_host_ = nullptr;
    float* mapped_device_ = nullptr;
    RoutedTable routed_host_;
    Slot* slots_ = nullptr;
    void* base_dev_ = nullptr;          // device copy of the zeroed table (publish(0))
    std::vector<std::unique_ptr<DeviceGeneration>> gens_;
    uint64_t published_ = 0;            // the generation whose table is in slots_ (0 = base)
    size_t capacity_ = 0;
    int device_ = -1;
    bool ready_ = false;
    int ranks_[110] = {};   // ten QSA layers x four, thirty GDN outputs, forty shared experts
};

}  // namespace basalt::models::qwen4exp::lora
