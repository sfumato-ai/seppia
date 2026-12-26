#include "models/nemotronh/internal.h"

#include "core/capacity.h"
#include "core/cuda_check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/uploader.h"
#include "models/common/qcache.h"
#include "models/nemotronh/load_host.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace seppia::models::nemotronh {

void Runtime::load_weights() {
    expert_files_ = std::make_unique<checkpoint::Bundle>(cfg_.model_path);
    const auto& bundle = *expert_files_;
    std::vector<Transfer> transfers;
    transfers.reserve(bundle.size());
    namespace cache = kernels::moe::cache;
    const auto& mp = cfg_.memory_plan;
    const bool window = mp.expert_window_bytes != 0;
    const auto pinned_bytes = window ? mp.expert_window_bytes : mp.expert_ram_bytes;
    const auto plan = plan_weights(bundle, &transfers, mp.expert_layers,
                                   cfg_.enable_spec ? k_expert_verify_rows : 1);
    if (mp.has_spilled_experts != (plan.host_bytes != 0) ||
        mp.expert_mmap_bytes != (window ? plan.host_bytes : 0) ||
        mp.expert_ram_bytes != (window ? 0 : plan.host_bytes) ||
        window != (mp.expert_backing == gpu::ExpertBacking::file_mmap)) {
        throw std::invalid_argument("nemotronh: expert backing mismatch");
    }
    std::size_t tables = 0;
    for (const auto& l : plan.layers) {
        if (l.live_slots < k_experts) tables += cache::bytes(k_experts, l.live_slots);
    }
    stage_bytes_ = plan.stage_bytes;
    const std::size_t free_bytes = cuda::available_vram_above_floor(-1, cfg_.vram_floor_bytes);
    const auto needed = plan.bytes + tables + stage_bytes_ + k_slot_bytes + graph_reserve(cfg_.enable_spec) +
                        scratch_bound(chunk_);
    if (needed > free_bytes) {
        throw std::runtime_error("nemotronh: insufficient free VRAM for planned weights and state");
    }
    const std::byte* host = nullptr;
    if (plan.host_bytes) {
        std::string error;
        auto pinned = cuda::try_pin(pinned_bytes, os::host_pin_headroom_bytes(), &error);
        if (pinned) host = static_cast<const std::byte*>(pinned->device_ptr(&error));
        if (!host) throw std::runtime_error("nemotronh: cannot pin CUDA expert backing: " + error);
        expert_host_ = std::move(*pinned);
        tables_.resize(tables);
        spill_.min_layer_live_slots = k_experts;
        spill_.max_layer_slots = k_experts;
    }
    weights_.resize(plan.bytes);
    const auto bf = [&](std::size_t off) { return reinterpret_cast<const Bf*>(weights_.at(off)); };
    const auto matrix = [&](const MatrixLayout& m) {
        return Matrix{reinterpret_cast<const uint32_t*>(weights_.at(m.trellis)),
                      reinterpret_cast<const uint16_t*>(weights_.at(m.suh)),
                      reinterpret_cast<const uint16_t*>(weights_.at(m.svh)),
                      m.inputs, m.outputs, m.tile_words};
    };
    embed_ = bf(plan.embeddings);
    final_norm_ = bf(plan.final_norm);
    head_ = matrix(plan.head);
    std::size_t table_off = 0;
    int total_slots = 0;
    for (int i = 0; i < k_layers; ++i) {
        const auto& p = plan.layers[i];
        auto& l = layers_[i];
        l.norm = bf(p.norm);
        l.in = matrix(p.in);
        l.out = matrix(p.out);
        if (k_pattern[i] == 'M') {
            l.ssm = {bf(p.conv), bf(p.bias), bf(p.a_log), bf(p.d), bf(p.dt_bias), bf(p.group_norm)};
        } else if (k_pattern[i] == 'E') {
            total_slots += p.live_slots;
            if (p.live_slots < k_experts) {
                auto& t = l.experts;
                t = cache::bind(tables_.at(table_off), k_experts, p.live_slots);
                table_off += cache::bytes(k_experts, p.live_slots);
                if (window) {
                    const auto bytes = k_window_header_bytes + k_experts * (p.in.bytes() + p.out.bytes());
                    if (bytes > pinned_bytes) throw std::invalid_argument("nemotronh: short expert window");
                    l.window = std::make_unique<ExpertWindow>();
                }
                for (const auto* m : {&p.in, &p.out}) {
                    const auto strides = m->strides();
                    const auto* src = host + (window ? k_window_header_bytes + (m->host_offset - p.in.host_offset)
                                                     : m->host_offset);
                    int plane = 0;
                    for (auto off : {m->trellis, m->suh, m->svh}) {
                        const auto stride = strides[plane++];
                        t.planes[t.plane_count++] = {src, weights_.at(off), stride};
                        src += k_experts * stride;
                    }
                }
                ++spill_.spilled_layers;
                spill_.min_layer_live_slots = std::min(spill_.min_layer_live_slots, p.live_slots);
            }
            l.shared_up = matrix(p.shared_up);
            l.shared_down = matrix(p.shared_down);
            l.gate = bf(p.gate);
            l.correction = reinterpret_cast<const float*>(weights_.at(p.correction));
        } else {
            l.k = matrix(p.k);
            l.v = matrix(p.v);
        }
    }

    std::vector<cuda::HostReadSlice> reads;
    std::vector<cuda::UploadSlice> slices;
    slices.reserve(transfers.size());
    std::vector<std::vector<Bf>> routers;
    for (const auto& transfer : transfers) {
        const auto& t = *transfer.tensor;
        if (transfer.spill_layer >= 0) {
            auto& l = layers_[transfer.spill_layer];
            if (l.window) {
                if (!t.data) throw std::invalid_argument("nemotronh: expert window needs mapped weights");
                l.window->sources[transfer.plane][transfer.expert] = t.data;
                if (transfer.expert < l.experts.live_slots) {
                    const auto& pl = l.experts.planes[transfer.plane];
                    auto* dst = pl.dst + transfer.expert * pl.stride_bytes;
                    slices.push_back({t.mapped, t.file_offset, t.bytes, dst, t.data});
                }
            } else {
                reads.push_back({t.mapped, t.file_offset, t.bytes, expert_host_.data() + transfer.offset, t.data});
            }
            continue;
        }
        auto* dst = weights_.at(transfer.offset);
        if (t.storage == weights::Storage::f16 && t.shape.size() == 2) {
            if (t.data == nullptr) {
                throw std::invalid_argument("nemotronh: router weights require host-readable data");
            }
            auto& gate = routers.emplace_back(t.bytes / sizeof(Bf));
            for (std::size_t j = 0; j < gate.size(); ++j) {
                __half value{};
                std::memcpy(&value, t.data + j * sizeof(value), sizeof(value));
                const float x = __half2float(value);
                gate[j] = __float2bfloat16_rn(x);
                if (__bfloat162float(gate[j]) != x) {
                    throw std::invalid_argument("nemotronh: router not exactly representable as bf16");
                }
            }
            slices.push_back({nullptr, 0, t.bytes, dst, reinterpret_cast<const std::byte*>(gate.data())});
        } else {
            slices.push_back({t.mapped, t.file_offset, t.bytes, dst, t.data});
        }
    }
    cuda::Uploader uploader;
    if (!reads.empty()) uploader.read_host_batch(reads);
    uploader.upload(slices, stream());
    uploader.drain();
    try {
        for (const auto& layer : layers_) {
            if (!layer.experts.is_backed()) continue;
            auto table = layer.experts;
            if (layer.window) {
                layer.window->init(layer.experts, expert_host_.data(), pinned_bytes, stage_failed_);
                table.plane_count = 0;
            }
            cache::seed(table, stream());
        }
        if (plan.host_bytes) cuda::sync_setup(stream());
    } catch (...) {
        cuda::drain_teardown(stream());
        throw;
    }
    if (!window) expert_files_.reset();
    log::info("nemotronh: gpu_expert_slots=" + std::to_string(total_slots) +
              " spilled_layers=" + std::to_string(spill_.spilled_layers) +
              " min_live=" + std::to_string(spill_.spilled_layers ? spill_.min_layer_live_slots : k_experts) +
              " pinned_expert_bytes=" + std::to_string(pinned_bytes) +
              " expert_stage_bytes=" + std::to_string(stage_bytes_) +
              " expert_payload_bytes=" + std::to_string(plan.host_bytes) +
              " expert_backing=" + (window ? "window" : host ? "copy" : "resident"));
    hash_ = math::fnv1a64(k_pattern, qcache::fingerprint(cfg_.model_path));
}

}  // namespace seppia::models::nemotronh
