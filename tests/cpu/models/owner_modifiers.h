#pragma once

#include "core/safetensors.h"
#include "edit/edit.h"
#include "engine/options.h"
#include "lora/lora.h"
#include "models/common/registry.h"
#include "models/inkling2/names.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::test::owner_modifiers {

using Storage = weights::Storage;
using Path = std::filesystem::path;

inline lora::Stack read_adapter(const Path& path) {
    const std::array<lora::File, 1> files{{{path, 1.f, lora::Apply::fold}}};
    const auto targets = models::inkling2::lora_linears(201024);
    return lora::open(files, targets, models::inkling2::lora_policy());
}

template <class Action>
void expect_bad_gate(Action action) {
    try {
        action();
    } catch (const std::runtime_error& error) {
        if (std::string_view(error.what()).find("lora_A is") != std::string_view::npos) return;
        throw;
    }
    fail_at(__FILE__, __LINE__, "LoRA A with transposed axes was accepted");
}

inline std::size_t check_gate(const Path& plain, const Path& padded, const Path& malformed,
                              int rank) {
    const std::string module = "model.llm.layers.0.mlp.gate";
    const std::vector<float> a(rank * 2304, 0.125f);
    const std::vector<float> b(rank * 128, 0.25f);
    std::array<safetensors::WriteTensor, 2> tensors{{
        {module + ".lora_A.weight", Storage::f32, {rank, 2304}, std::as_bytes(std::span(a))},
        {module + ".lora_B.weight", Storage::f32, {128, rank}, std::as_bytes(std::span(b))},
    }};
    safetensors::write_file(plain, tensors);
    safetensors::write_file(padded, tensors, {{"note", std::string(4096, 'z')}});
    SEPPIA_TEST_CHECK(std::filesystem::file_size(padded) > std::filesystem::file_size(plain));
    const auto read = [&](const Path& path) {
        return lora::read_host(read_adapter(path), lora::Apply::fold, "layers.0.mlp.router.weight");
    };
    const auto left = read(plain);
    const auto right = read(padded);
    const std::size_t padded_rank = ((rank + 7) / 8) * 8;
    SEPPIA_TEST_EQ(left.items.size(), 1u);
    SEPPIA_TEST_EQ(right.items.size(), 1u);
    const std::size_t expected = padded_rank * (2304 + 128) * 2u;
    SEPPIA_TEST_EQ(left.storage.size(), expected);
    SEPPIA_TEST_EQ(left.storage, right.storage);
    tensors[0].shape = {2304, rank};
    safetensors::write_file(malformed, tensors);
    expect_bad_gate([&] { (void)read(malformed); });
    return expected;
}

inline std::size_t check_experts(const Path& path, int ea, int eb) {
    const std::string name = "layers.0.mlp.experts.w1";
    const std::vector<float> a(ea * 3 * 2304, 0.125f);
    const std::vector<float> b(eb * 1152 * 3, 0.25f);
    const std::array<safetensors::WriteTensor, 2> tensors{{
        {name + ".lora_A.weight", Storage::f32, {ea, 3, 2304}, std::as_bytes(std::span(a))},
        {name + ".lora_B.weight", Storage::f32, {eb, 1152, 3}, std::as_bytes(std::span(b))},
    }};
    safetensors::write_file(path, tensors);
    const auto stack = read_adapter(path);
    const auto expected = (a.size() + b.size()) * 2;
    SEPPIA_TEST_EQ(lora::moe_factor_bytes(stack, lora::Apply::fold, name), expected);
    std::vector<std::byte> bytes(expected + 32, std::byte{0x5a});
    const auto address = reinterpret_cast<std::uintptr_t>(bytes.data());
    const auto factors = lora::read_moe_factors_host(stack, lora::Apply::fold, name,
                                                     bytes.data(), address);
    SEPPIA_TEST_EQ(factors.size(), 1u);
    const auto& item = factors[0];
    SEPPIA_TEST_EQ(item.a_experts, ea);
    SEPPIA_TEST_EQ(item.b_experts, eb);
    SEPPIA_TEST_EQ(item.rank, 3);
    SEPPIA_TEST_EQ(reinterpret_cast<std::uintptr_t>(item.a), address);
    SEPPIA_TEST_EQ(reinterpret_cast<std::uintptr_t>(item.b), address + a.size() * 2);
    SEPPIA_TEST_EQ(item.a[a.size() - 1], 0x3e00);
    SEPPIA_TEST_EQ(item.b[b.size() - 1], 0x3e80);
    for (auto byte : std::span(bytes).last(32)) SEPPIA_TEST_EQ(byte, std::byte{0x5a});
    return expected;
}

inline void write_steering(const Path& path, int visits, int active) {
    const std::vector<float> vectors(static_cast<std::size_t>(visits) * 2304, 1.f);
    std::vector<float> scale(visits, 0.f);
    std::fill_n(scale.begin(), active, 0.5f);
    const std::array<safetensors::WriteTensor, 2> tensors{{
        {"mlp_vecs", Storage::f32, {visits, 2304}, std::as_bytes(std::span(vectors))},
        {"mlp_alpha", Storage::f32, {visits}, std::as_bytes(std::span(scale))},
    }};
    safetensors::write_file(path, tensors);
}

inline void check(const Options& baseline, const models::DetectedModel& model,
                  const PlanHardware& hardware) {
    TempDir tmp("seppia_owner_modifiers");
    const auto gate = tmp.child("gate.safetensors");
    const auto padded = tmp.child("padded.safetensors");
    const auto malformed = tmp.child("malformed.safetensors");
    const auto experts = tmp.child("experts.safetensors");
    const auto steer = tmp.child("steer.safetensors");
    const auto measure = [&](const Options& options) {
        auto result = plan_model_memory(options, model, hardware);
        if (!result.plan.is_feasible) throw std::runtime_error(result.plan.reject_reason);
        return result;
    };
    const auto base = measure(baseline);
    const auto check_bytes = [&](const Options& options, std::size_t temporary,
                                 std::size_t resident, std::size_t edits) {
        const auto result = measure(options);
        SEPPIA_TEST_EQ(result.footprint.lora_stage_bytes, temporary);
        SEPPIA_TEST_EQ(result.edit.blob.size(), edits);
        SEPPIA_TEST_EQ(result.footprint.static_dense_bytes,
                       base.footprint.static_dense_bytes + resident + edits);
        SEPPIA_TEST_EQ(result.plan.cards.at(0).static_weights_bytes,
                       base.plan.cards.at(0).static_weights_bytes + resident + edits);
    };
    Options options = baseline;
    std::size_t gate_stage = 0;
    for (int rank : {1, 7, 8, 9, 15, 16, 17}) {
        gate_stage = check_gate(gate, padded, malformed, rank);
        options.loras = {{.id = "gate", .path = gate}};
        check_bytes(options, gate_stage, 0, 0);
        options.loras.front().path = padded;
        check_bytes(options, gate_stage, 0, 0);
        options.loras.front().path = malformed;
        expect_bad_gate([&] { (void)measure(options); });
    }
    const auto visits = model.config.effective_visits();
    SEPPIA_TEST_CHECK(visits > 2);
    options.loras.clear();
    options.edit.steer_path = steer;
    for (const int active : {0, 1, 2, visits}) {
        write_steering(steer, visits, active);
        const auto expected = static_cast<std::size_t>(active) * 2304 * 4;
        SEPPIA_TEST_EQ(edit::parse(options.edit, model.config).blob.size(), expected);
        check_bytes(options, 0, 0, expected);
    }
    options.edit.steer_scale = 0.f;
    SEPPIA_TEST_EQ(edit::parse(options.edit, model.config).blob.size(), 0u);
    check_bytes(options, 0, 0, 0);
    options.edit = {};
    for (const int ea : {1, 128}) {
        for (const int eb : {1, 128}) {
            const auto payload = check_experts(experts, ea, eb);
            options.loras = {{.id = "experts", .path = experts, .strength = 0.f}};
            check_bytes(options, 0, 0, 0);
            options.loras.front().strength = 1.f;
            check_bytes(options, 0, payload, 0);
            options.loras.push_back({.id = "gate", .path = padded});
            options.edit.steer_path = steer;
            check_bytes(options, gate_stage, payload, visits * 2304u * 4);
            options.edit = {};
        }
    }
}

}  // namespace seppia::test::owner_modifiers
