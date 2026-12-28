#include "gguf_writer.h"
#include "models/common/adapter_stage.h"
#include "models/common/footprint.h"
#include "models/common/graph_host.h"
#include "models/common/head_policy.h"
#include "test_support.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace seppia {
namespace {

struct FakeGraphHandle {
    int captures = 0;
    int instantiations = 0;
    int launches = 0;
    bool replayed = false;

    template <class Fn>
    void capture(Stream, Fn&& fn) {
        ++captures;
        fn();
    }
    void instantiate(Stream) { ++instantiations; }
    void launch(Stream) {
        ++launches;
        replayed = true;
    }
    bool has_replayed() const noexcept { return replayed; }
    void destroy_handles() noexcept { replayed = false; }
    void reset() noexcept { replayed = false; }
};

struct FakeGraphOps {
    template <class Fn>
    static void with_prepare_budget(std::size_t, Fn&& fn) {
        fn();
    }
    template <class Fn>
    static void release_and_trim(Stream, Fn&& fn) noexcept {
        fn();
    }
    static const char* capture_unsupported_reason(const std::exception&) noexcept {
        return nullptr;
    }
};

void test_step_key_and_seal() {
    static_assert(std::is_trivially_copyable_v<model::StepKey>);
    static_assert(!std::is_polymorphic_v<model::StepKey>);
    static_assert(model::StepKeyLike<model::StepKey>);

    model::StepKey a{
        .bucket_rows = 4,
        .bucket_slots = 2,
        .head_kind = static_cast<std::uint8_t>(model::StepHeadKind::pruned_argmax),
        .step_kind = static_cast<std::uint8_t>(model::StepKind::batch_verify),
        .kv_format = static_cast<std::uint8_t>(kv::Format::fp8),
        .flags = 0x5u,
        .kv_generation = 7u,
        .device_index = 0,
        .active_lora_hash = 0x1111u,
        .edit_plan_hash = 0x2222u,
        .family_bits = 0x3333u,
    };
    model::StepKey b = a;
    SEPPIA_TEST_CHECK(a == b);
    b.family_bits ^= 1u;
    SEPPIA_TEST_CHECK(!(a == b));
    b = a;
    b.edit_plan_hash ^= 1u;
    SEPPIA_TEST_CHECK(!(a == b));
    b = a;
    b.active_lora_hash ^= 1u;
    SEPPIA_TEST_CHECK(!(a == b));
    b = a;
    b.kv_generation += 1u;
    SEPPIA_TEST_CHECK(!(a == b));
    b = a;
    b.device_index = 1;
    SEPPIA_TEST_CHECK(!(a == b));

    model::BasicGraphCache<model::StepKey, std::monostate, 4, FakeGraphHandle, FakeGraphOps, true>
        cache;
    SEPPIA_TEST_CHECK(!cache.is_sealed());
    int body_runs = 0;
    cache.prepare(0, [&] {
        const auto res =
            model::prepare_graph<model::GraphUse::prepare>(cache, a, nullptr, [&] { ++body_runs; });
        SEPPIA_TEST_CHECK(res.status == model::GraphReplay::captured);
    });
    SEPPIA_TEST_EQ(body_runs, 1);

    cache.seal();
    SEPPIA_TEST_CHECK(cache.is_sealed());

    const auto hit = model::capture_or_replay(cache, a, nullptr, [&] { ++body_runs; });
    SEPPIA_TEST_CHECK(hit.status == model::GraphReplay::hit);
    SEPPIA_TEST_EQ(body_runs, 1);

    model::StepKey unseen = a;
    unseen.bucket_rows = 8;
    const auto before_live_inst = perf::state().live_graph_instantiations.load();
    const auto blocked = model::capture_or_replay(cache, unseen, nullptr, [&] { ++body_runs; });
    SEPPIA_TEST_CHECK(blocked.status == model::GraphReplay::fallback);
    SEPPIA_TEST_CHECK(blocked.error != nullptr &&
                      std::string_view(blocked.error) == "graph_cache_sealed");
    SEPPIA_TEST_EQ(body_runs, 1);
    SEPPIA_TEST_EQ(perf::state().live_graph_instantiations.load(), before_live_inst);
    SEPPIA_TEST_CHECK(!cache.contains(unseen));

    cache.prepare(0, [&] {
        const auto res = model::prepare_graph<model::GraphUse::prepare>(
            cache, unseen, nullptr, [&] { ++body_runs; });
        SEPPIA_TEST_CHECK(res.status == model::GraphReplay::captured);
    });
    SEPPIA_TEST_CHECK(cache.contains(unseen));

    cache.seal();
    SEPPIA_TEST_CHECK(cache.is_sealed());
    cache.clear(nullptr);
    SEPPIA_TEST_CHECK(!cache.is_sealed());
    SEPPIA_TEST_CHECK(cache.entries.empty());

    const auto post_clear = model::capture_or_replay(cache, a, nullptr, [&] { ++body_runs; });
    SEPPIA_TEST_CHECK(post_clear.status == model::GraphReplay::captured);
    SEPPIA_TEST_CHECK(cache.contains(a));
}

void test_lora_alias_table() {
    lora::AliasTable tbl{
        .bundle = nullptr,
        .is_gguf = false,
        .hf_prefix = "model.language_model.",
        .num_layers = 4,
        .layer_kinds = {1u, 2u, 1u, 2u},
        .globals =
            {
                {"lm_head", "lm_head.weight", 0, false},
                {"output", "lm_head.weight", 0, false},
                {"embed_tokens", "model.language_model.embed_tokens.weight", 0, false},
            },
        .layer_rules =
            {
                {"self_attn.q_proj", "attn_q.weight", "self_attn.q_proj.weight", "attn_qkv.weight",
                 0, true, false, 1u},
                {"linear_attn.out_proj", "ssm_out.weight", "linear_attn.out_proj.weight", {}, 0,
                 false, false, 2u},
            },
    };

    const auto head = tbl.resolve("output.weight");
    SEPPIA_TEST_CHECK(head.has_value() && head->target_key == "lm_head.weight");

    const auto q0 = tbl.resolve("model.layers.0.self_attn.q_proj.weight");
    SEPPIA_TEST_CHECK(q0.has_value() &&
                      q0->target_key == "model.language_model.layers.0.self_attn.q_proj.weight");
    SEPPIA_TEST_CHECK(!tbl.resolve("model.layers.1.self_attn.q_proj.weight").has_value());

    const auto s1 = tbl.resolve("model.layers.1.linear_attn.out_proj");
    SEPPIA_TEST_CHECK(s1.has_value() &&
                      s1->target_key == "model.language_model.layers.1.linear_attn.out_proj.weight");
    SEPPIA_TEST_CHECK(!tbl.resolve("model.layers.9.self_attn.q_proj").has_value());
}

void test_footprint_finalizer_and_kv_mask() {
    gpu::Facts amp{};
    amp.cc_major = 8;
    amp.cc_minor = 6;
    amp.has_fp8 = false;

    gpu::Facts ada{};
    ada.cc_major = 8;
    ada.cc_minor = 9;
    ada.has_fp8 = true;

    gpu::Profile prof{};
    SEPPIA_TEST_CHECK(models::resolve_default_kv_format(amp, prof) == kv::Format::int8);
    SEPPIA_TEST_CHECK(models::resolve_default_kv_format(ada, prof) == kv::Format::fp8);

    const std::uint32_t only_bf16 = models::kv_format_bit(kv::Format::bf16);
    SEPPIA_TEST_CHECK(models::resolve_default_kv_format(ada, prof, only_bf16) == kv::Format::bf16);

    models::FootprintProbeInput in{};
    in.facts = ada;
    in.profile = prof;
    in.profile.precision.kv = kv::Format::seal4;
    in.config.num_layers = 8;
    in.config.num_visits = 8;
    in.config.full_visits = 4;
    in.config.hidden = 2048;
    in.config.q_heads = 16;
    in.config.kv_heads = 4;
    in.config.head_dim = 128;
    in.config.vocab_size = 32768;

    gpu::ModelFootprint fp{};
    const std::uint32_t mask = models::kv_format_bit(kv::Format::fp8) |
                               models::kv_format_bit(kv::Format::seal4) |
                               models::kv_format_bit(kv::Format::bf16);
    const models::FamilyFootprintSpec spec{
        .kv_layout = models::KvLayoutKind::gqa_qsa,
        .supported_kv_mask = mask,
        .full_layers = 4,
        .page_tokens = kernels::attn::k_kv_page_tokens,
        .extra_kv_bytes_per_token = 64,
        .base_slot_state_bytes = 4096,
        .family_checkpoint_bytes = 2048,
        .family_has_checkpoints = true,
        .family_verify_row_bytes = 8192,
        .seal_verify_row_extra_bytes = 1024,
        .seal_fixed_extra_bytes = 4096,
        .base_fixed_bytes = 512,
        .min_prefill_chunk_tokens = 256,
        .min_verify_rows = 16,
    };
    models::finalize_family_footprint(fp, spec, in);

    SEPPIA_TEST_CHECK(fp.default_kv_format == kv::Format::fp8);
    SEPPIA_TEST_EQ(fp.min_prefill_chunk_tokens, 256);
    SEPPIA_TEST_EQ(fp.min_verify_rows, 16);
    SEPPIA_TEST_EQ(fp.kv_by_format[static_cast<std::size_t>(kv::Format::int4)].page_tokens, 0);
    const auto& fp8_kv = fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)];
    const auto& seal_kv = fp.kv_by_format[static_cast<std::size_t>(kv::Format::seal4)];
    SEPPIA_TEST_EQ(fp8_kv.page_tokens, kernels::attn::k_kv_page_tokens);
    SEPPIA_TEST_CHECK(fp8_kv.keys.stride_bytes > 0u);
    SEPPIA_TEST_EQ(fp8_kv.index.stride_bytes, 64u * static_cast<std::size_t>(fp8_kv.page_tokens));
    SEPPIA_TEST_EQ(fp8_kv.index.copies, 4u);
    const std::size_t sampler_slot = models::sampler_per_slot_state_bytes(in.config.vocab_size);
    const std::size_t sampler_verify = models::sampler_per_verify_row_bytes(in.config.vocab_size);
    SEPPIA_TEST_EQ(fp8_kv.bytes_per_slot_state, 4096u + sampler_slot);
    SEPPIA_TEST_EQ(fp8_kv.bytes_per_verify_row, 8192u + sampler_verify);
    SEPPIA_TEST_EQ(fp8_kv.fixed_bytes, 512u);

    const std::size_t expected_seal = models::seal_slot_state_bytes(in.config, 4u);
    SEPPIA_TEST_CHECK(expected_seal > 0u);
    SEPPIA_TEST_EQ(seal_kv.bytes_per_checkpoint, 2048u + expected_seal);
    SEPPIA_TEST_EQ(seal_kv.bytes_per_slot_state,
                   std::max<std::size_t>(4096u, 2048u + expected_seal) + sampler_slot);
    SEPPIA_TEST_EQ(seal_kv.bytes_per_verify_row, 8192u + 1024u + sampler_verify);
    SEPPIA_TEST_EQ(seal_kv.fixed_bytes, 512u + 4096u);
    SEPPIA_TEST_EQ(fp.bytes_per_checkpoint, seal_kv.bytes_per_checkpoint);
    SEPPIA_TEST_EQ(fp.bytes_per_slot_state, seal_kv.bytes_per_slot_state);
    SEPPIA_TEST_EQ(fp.bytes_per_verify_row, seal_kv.bytes_per_verify_row);
}

void test_head_policy_extended_paths() {
    models::HeadQuery q{};
    q.m = 1;
    q.top_k = 1;
    q.has_exl3_topk = true;
    q.has_gemv_topk = true;
    SEPPIA_TEST_CHECK(models::select_head_path(q) == models::HeadPath::exl3_gemv_topk);
    SEPPIA_TEST_CHECK(models::supports_graphed_tree_verify(q, false));

    q.has_exl3_topk = false;
    SEPPIA_TEST_CHECK(models::select_head_path(q) == models::HeadPath::gemv_topk);
    SEPPIA_TEST_CHECK(models::supports_graphed_tree_verify(q, false));

    q.top_k = 8;
    SEPPIA_TEST_CHECK(models::select_head_path(q) == models::HeadPath::gemv_topk);
    q.has_exl3_topk = true;
    SEPPIA_TEST_CHECK(models::select_head_path(q) == models::HeadPath::exl3_gemv_topk);
    q.has_s8tc_q6k = true;
    SEPPIA_TEST_CHECK(models::select_head_path(q) == models::HeadPath::s8tc_q6k_topk);
    q.has_pruned = true;
    SEPPIA_TEST_CHECK(models::select_head_path(q) == models::HeadPath::pruned_topk);
}

void test_probe_standard_footprint_unconditional_folded_layout() {
    const test::TempDir tmp("probe_folded_stage1");
    const std::filesystem::path model_path = tmp.child("tiny.gguf");
    const std::filesystem::path lora_path = tmp.child("tiny_lora.gguf");

    constexpr int k_rows = 32;
    constexpr int k_cols = 32;
    constexpr int k_rank = 4;
    const std::size_t mat_bytes = static_cast<std::size_t>(k_rows) * k_cols * sizeof(float);
    const std::size_t a_bytes = static_cast<std::size_t>(k_rank) * k_cols * sizeof(float);
    const std::size_t b_bytes = static_cast<std::size_t>(k_rows) * k_rank * sizeof(float);

    {
        test::GgufWriter w;
        w.header(1, 1);
        w.kv_str("general.architecture", "test_arch");
        w.str("blk.0.attn_q.weight");
        w.pod<std::uint32_t>(2);
        w.pod<std::uint64_t>(k_cols);
        w.pod<std::uint64_t>(k_rows);
        w.pod<std::uint32_t>(0);
        w.pod<std::uint64_t>(0);
        w.pad_to(32);
        std::vector<std::byte> zeros(mat_bytes, std::byte{0});
        w.raw(zeros.data(), zeros.size());
        w.write_to(model_path);
    }
    {
        test::GgufWriter w;
        w.header(2, 4);
        w.kv_str("general.type", "adapter");
        w.kv_str("adapter.type", "lora");
        w.kv_str("general.architecture", "test_arch");
        w.kv_f32("adapter.lora.alpha", 4.0f);

        w.str("blk.0.attn_q.weight.lora_a");
        w.pod<std::uint32_t>(2);
        w.pod<std::uint64_t>(k_cols);
        w.pod<std::uint64_t>(k_rank);
        w.pod<std::uint32_t>(0);
        w.pod<std::uint64_t>(0);

        const std::uint64_t b_off = ((a_bytes + 31u) / 32u) * 32u;
        w.str("blk.0.attn_q.weight.lora_b");
        w.pod<std::uint32_t>(2);
        w.pod<std::uint64_t>(k_rank);
        w.pod<std::uint64_t>(k_rows);
        w.pod<std::uint32_t>(0);
        w.pod<std::uint64_t>(b_off);

        w.pad_to(32);
        const std::size_t data_start = w.buf.size();
        const std::vector<float> a_vals(static_cast<std::size_t>(k_rank) * k_cols, 0.5f);
        const std::vector<float> b_vals(static_cast<std::size_t>(k_rows) * k_rank, 0.25f);
        w.raw(a_vals.data(), a_bytes);
        w.buf.resize(data_start + static_cast<std::size_t>(b_off), std::byte{0});
        w.raw(b_vals.data(), b_bytes);
        w.write_to(lora_path);
    }

    models::FootprintProbeInput in{};
    in.model_path = model_path;
    in.loras = {{lora_path, 1.0f}};
    in.config.num_layers = 1;
    in.config.hidden = k_cols;
    in.config.vocab_size = 64;
    in.facts.cc_major = 8;
    in.facts.cc_minor = 9;
    in.facts.has_fp8 = true;

    bool select_called_for_folded = false;
    auto select = [&](models::DenseTensor& tensor, const models::FootprintProbeInput&,
                      const weights::checkpoint::Bundle&) -> weights::DensePlanes {
        if (tensor.src.name == "blk.0.attn_q.weight") select_called_for_folded = true;
        return tensor.encoded();
    };
    auto open_adapters = [&](const weights::checkpoint::Bundle&) {
        const std::array<lora::Linear, 1> linears{{{"blk.0.attn_q.weight", k_rows, k_cols}}};
        return lora::open_folded(in.loras, linears);
    };

    const gpu::ModelFootprint fp = models::probe_standard_footprint(
        in, models::standard_tensor_schema(), nullptr, select,
        {.fold_policy = {.fold_scratch = std::size_t{4} << 20}}, open_adapters);
    SEPPIA_TEST_CHECK(!select_called_for_folded);
    SEPPIA_TEST_CHECK(fp.lora_stage_bytes >= (std::size_t{4} << 20));
    SEPPIA_TEST_CHECK(fp.static_dense_bytes > 0u);
}

void test_gguf_meta_move_assign() {
    test::TempDir tmp("shared_core_gguf_meta_move");
    const auto p_a = tmp.child("a.gguf");
    const auto p_b = tmp.child("b.gguf");
    auto write_one = [](const std::filesystem::path& p, std::string_view arch) {
        test::GgufWriter w;
        w.header(1, 1);
        w.kv_str("general.architecture", arch);
        const std::array<float, 2> vals = {1.0f, 2.0f};
        w.add_f32_tensor("t0", {2}, vals);
        w.emit_tensors();
        w.write_to(p);
    };
    write_one(p_a, "arch_a");
    write_one(p_b, "arch_b");

    auto ma = weights::checkpoint::open_gguf_meta(p_a);
    auto mb = weights::checkpoint::open_gguf_meta(p_b);
    SEPPIA_TEST_CHECK(ma.has_value() && mb.has_value());
    SEPPIA_TEST_EQ((*ma)->kv_string("general.architecture").value_or(""), std::string("arch_a"));
    *ma = std::move(*mb);
    SEPPIA_TEST_EQ(ma->path, p_b);
    SEPPIA_TEST_EQ((*ma)->kv_string("general.architecture").value_or(""), std::string("arch_b"));
}

}  // namespace
}  // namespace seppia

int main() {
    return seppia::test::run("models_shared_core_stage1", [] {
        seppia::test_step_key_and_seal();
        seppia::test_lora_alias_table();
        seppia::test_footprint_finalizer_and_kv_mask();
        seppia::test_head_policy_extended_paths();
        seppia::test_probe_standard_footprint_unconditional_folded_layout();
        seppia::test_gguf_meta_move_assign();
    });
}
