#include "models/common/dflash2_config.h"
#include "models/common/exl3_host.h"
#include "models/common/probe.h"
#include "models/nemotronh/arch.h"
#include "models/nemotronh/load_host.h"
#include "models/nemotronh/probe.h"
#include "models/nemotronh/prompt.h"
#include "test_support.h"

#include <nlohmann/json.hpp>

#include <stdexcept>

namespace {

using namespace seppia;
using namespace seppia::models::nemotronh;

void test_probe() {
    const auto& f = family();
    SEPPIA_TEST_CHECK(models::find_family(f.id) != nullptr);
    SEPPIA_TEST_CHECK(models::probe_family("nemotron_h") == models::find_family(f.id));
    SEPPIA_TEST_CHECK(models::probe_family("NemotronHForCausalLM") == models::find_family(f.id));
    SEPPIA_TEST_CHECK(!f.matches_arch("nemotron_h_omni"));
    SEPPIA_TEST_CHECK(!f.matches_arch("nemotron"));
    auto cfg = f.default_config();
    nlohmann::json text = {
        {"hidden_size", 2688}, {"num_hidden_layers", 52},
        {"hybrid_override_pattern", "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"},
        {"num_attention_heads", 32}, {"num_key_value_heads", 2}, {"head_dim", 128},
        {"vocab_size", 131072}, {"n_routed_experts", 128}, {"num_experts_per_tok", 6},
        {"n_shared_experts", 1}, {"n_group", 1}, {"topk_group", 1}, {"norm_topk_prob", true},
        {"routed_scaling_factor", 2.5}, {"moe_intermediate_size", 1856},
        {"moe_shared_expert_intermediate_size", 3712}, {"mlp_hidden_act", "relu2"},
        {"mamba_hidden_act", "silu"}, {"mamba_head_dim", 64}, {"mamba_num_heads", 64},
        {"n_groups", 8}, {"ssm_state_size", 128}, {"conv_kernel", 4},
        {"use_conv_bias", true}, {"mamba_proj_bias", false}, {"attention_bias", false},
        {"mlp_bias", false}, {"residual_in_fp32", false}, {"layer_norm_epsilon", 1.0e-5},
        {"max_position_embeddings", 1048576}, {"partial_rotary_factor", 1.0},
        {"quantization_config", {{"quant_method", "exl3"}, {"codebook", "mul1"}}},
    };
    const models::JsonProbeView view{text, text};
    models::parse_common_json(view, cfg);
    f.parse_json(view, cfg);
    SEPPIA_TEST_EQ(cfg.rotary_dim, 0);
    SEPPIA_TEST_EQ(cfg.full_visits, 6);
    SEPPIA_TEST_CHECK(cfg.router_score == RouterScore::normalized_sigmoid_score_bias);
    SEPPIA_TEST_EQ(cfg.routed_scaling_factor, 2.5f);
    SEPPIA_TEST_EQ(k_ssm_layers, 23);
    SEPPIA_TEST_EQ(k_padded_inter, 1920);
    SEPPIA_TEST_EQ(page_layout(kv::Format::bf16).bytes(), 16u * 6144u);
    SEPPIA_TEST_EQ(page_layout(kv::Format::fp8).bytes(), 16u * (3072u + 96u));
    SEPPIA_TEST_EQ(page_layout(kv::Format::int8).bytes(), 16u * (3072u + 192u));
    SEPPIA_TEST_CHECK(f.chat_dialect().required_stops[0] == "<|im_end|>");
    SEPPIA_TEST_CHECK(f.chat_dialect().required_stops[1] == "</s>");
    for (auto key : {"num_hidden_layers", "n_groups", "conv_kernel", "n_routed_experts",
                     "ssm_state_size", "num_experts_per_tok", "routed_scaling_factor"}) {
        auto good = text[key];
        text[key] = 0;
        SEPPIA_TEST_THROWS(f.parse_json(view, cfg), std::invalid_argument);
        text[key] = good;
    }
    text["quantization_config"]["codebook"] = "mcg";
    SEPPIA_TEST_THROWS(f.parse_json(view, cfg), std::invalid_argument);
    text["quantization_config"]["codebook"] = "mul1";
    text["hybrid_override_pattern"] = "ME";
    SEPPIA_TEST_THROWS(f.parse_json(view, cfg), std::invalid_argument);
}

void test_configure() {
    const auto& f = family();
    Options options{};
    f.configure(options);
    SEPPIA_TEST_EQ(options.max_batch_slots, 1);
    SEPPIA_TEST_CHECK(!options.kv_grow && options.cache_isolation == tier::CacheIsolation::off);
    SEPPIA_TEST_CHECK(options.overrides.drafter == draft::Kind::none);
    SEPPIA_TEST_CHECK(options.overrides.vision_mode == gpu::VisionMode::off);
    SEPPIA_TEST_CHECK(options.overrides.dense_repack == gpu::DenseRepackMode::native);
    options.overrides.vision_mode = gpu::VisionMode::resident;
    SEPPIA_TEST_THROWS(f.configure(options), std::invalid_argument);
    options.overrides.vision_mode = gpu::VisionMode::off;
    options.overrides.dense_repack = gpu::DenseRepackMode::fp8;
    SEPPIA_TEST_THROWS(f.configure(options), std::invalid_argument);
    options.overrides.dense_repack = gpu::DenseRepackMode::native;
    options.max_batch_slots = 2;
    SEPPIA_TEST_THROWS(f.configure(options), std::invalid_argument);
    options.max_batch_slots = 1;
    options.overrides.drafter = draft::Kind::dflash2;
    SEPPIA_TEST_THROWS(f.configure(options), std::invalid_argument);
    options.overrides.drafter = draft::Kind::none;
    options.overrides.draft = weights::DenseFormat::int8;
    SEPPIA_TEST_THROWS(f.configure(options), std::invalid_argument);
    options.overrides.draft.reset();
    options.overrides.kv = kv::Format::seal2;
    SEPPIA_TEST_THROWS(f.configure(options), std::invalid_argument);
    options.overrides.kv = kv::Format::fp8;
    f.configure(options);
    SEPPIA_TEST_CHECK(options.overrides.kv == kv::Format::fp8);
    Options cached{};
    cached.cache_isolation = tier::CacheIsolation::tenant;
    cached.checkpoint_slots = 3;
    f.configure(cached);
    SEPPIA_TEST_CHECK(cached.cache_isolation == tier::CacheIsolation::tenant);
    SEPPIA_TEST_EQ(cached.checkpoint_slots.value(), 3);
    cached.tier.host_mode = tier::HostMode::fixed_bytes;
    cached.tier.host_budget_bytes = 128u << 20;
    f.configure(cached);
    SEPPIA_TEST_CHECK(cached.tier.host_mode == tier::HostMode::fixed_bytes);
    cached.checkpoint_slots = 0;
    SEPPIA_TEST_THROWS(f.configure(cached), std::invalid_argument);
}

void test_drafter() {
    using Format = weights::DenseFormat;
    dflash2::Config dc;
    dc.hidden_size = k_hidden;
    dc.num_layers = 5;
    dc.num_attention_heads = k_heads;
    dc.num_kv_heads = k_kv_heads;
    dc.intermediate_size = 7168;
    dc.head_dim = k_head_dim;
    dc.vocab_size = k_vocab;
    dc.target_layer_ids.assign(k_tap_layers.begin(), k_tap_layers.end());
    dc.conv_kernel_size = 2;
    dc.conv_group_size = 16;
    dc.selector_rank = 256;
    dc.exl3_mul1_weights = true;
    const auto bf16_vram = dflash2::estimate_dflash2_vram_bytes(dc, Format::bf16, 0, false);
    const auto bf16_host = dflash2::estimate_dflash2_vram_bytes(dc, Format::bf16, 0, true);
    const auto int8_vram = dflash2::estimate_dflash2_vram_bytes(dc, Format::int8, 0, false);
    const auto int8_host = dflash2::estimate_dflash2_vram_bytes(dc, Format::int8, 0, true);
    SEPPIA_TEST_CHECK(bf16_vram > bf16_host);
    SEPPIA_TEST_CHECK(int8_vram > int8_host);
    SEPPIA_TEST_EQ(bf16_vram - bf16_host,
                   dflash2::plan_codebook_layout(k_vocab, dc.selector_rank, Format::bf16)
                       .total_bytes);
    SEPPIA_TEST_EQ(int8_vram - int8_host,
                   dflash2::plan_codebook_layout(k_vocab, dc.selector_rank, Format::int8)
                       .total_bytes);
    dflash2::Config generic = dc;
    generic.exl3_mul1_weights = false;
    const auto generic_vram = dflash2::estimate_dflash2_vram_bytes(generic, Format::int8, 0, false);
    const auto generic_host = dflash2::estimate_dflash2_vram_bytes(generic, Format::int8, 0, true);
    SEPPIA_TEST_CHECK(int8_vram > generic_vram);
    SEPPIA_TEST_CHECK(int8_host > generic_host);
    const auto mul1_runtime = dflash2::estimate_dflash2_runtime_footprint(
        dc, Format::int8, dflash2::ShortlistMode::full);
    const auto generic_runtime = dflash2::estimate_dflash2_runtime_footprint(
        generic, Format::int8, dflash2::ShortlistMode::full);
    SEPPIA_TEST_CHECK(mul1_runtime.bytes > generic_runtime.bytes);
    SEPPIA_TEST_EQ(dflash2::estimate_dflash2_vram_bytes(dc, Format::int4, 0, false), 0u);
    SEPPIA_TEST_EQ(dflash2::estimate_dflash2_vram_bytes(dc, Format::fp8, 0, false), 0u);
    Options o{};
    o.drafter.weights_path = "local-draft";
    family().configure(o);
    SEPPIA_TEST_CHECK(o.overrides.drafter == draft::Kind::dflash2);
    SEPPIA_TEST_CHECK(o.overrides.draft == weights::DenseFormat::bf16);
    SEPPIA_TEST_CHECK(o.drafter.tree_mode == draft::TreeMode::off);
    SEPPIA_TEST_CHECK(!o.drafter.has_dflash2_suffix && !o.use_multi_slot_spec);
    o.drafter.max_tokens = 8;
    SEPPIA_TEST_THROWS(family().configure(o), std::invalid_argument);
    o.drafter.max_tokens = 7;
    o.drafter.tree_mode = draft::TreeMode::fixed;
    SEPPIA_TEST_THROWS(family().configure(o), std::invalid_argument);
    o.drafter.tree_mode = draft::TreeMode::off;
    o.overrides.draft = weights::DenseFormat::int8;
    o.drafter.host_codebooks = true;
    family().configure(o);
    SEPPIA_TEST_CHECK(o.drafter.host_codebooks.value_or(false));
    SEPPIA_TEST_CHECK(o.overrides.draft == weights::DenseFormat::int8);
    o.drafter.host_codebooks = false;
    o.overrides.draft = weights::DenseFormat::int4;
    SEPPIA_TEST_THROWS(family().configure(o), std::invalid_argument);
    o.overrides.draft.reset();
    o.overrides.drafter = draft::Kind::mtp;
    SEPPIA_TEST_THROWS(family().configure(o), std::invalid_argument);
    o.overrides.drafter = draft::Kind::hybrid;
    family().configure(o);
    SEPPIA_TEST_CHECK(o.drafter.has_dflash2_suffix);
    o.overrides.drafter = draft::Kind::suffix;
    SEPPIA_TEST_THROWS(family().configure(o), std::invalid_argument);
    o.drafter.weights_path.reset();
    o.overrides.draft.reset();
    family().configure(o);
    SEPPIA_TEST_CHECK(o.overrides.drafter == draft::Kind::suffix);
}

void test_placement() {
    Options o{};
    o.moe_host_bytes = 8ull << 30;
    family().configure(o);
    SEPPIA_TEST_CHECK(o.spill_mode == SpillMode::gpu);
    o.spill_mode = SpillMode::hybrid;
    SEPPIA_TEST_THROWS(family().configure(o), std::invalid_argument);
    o.spill_mode = SpillMode::gpu;
    o.peer_gpu_ids.push_back(1);
    SEPPIA_TEST_THROWS(family().configure(o), std::invalid_argument);
    gpu::LayerExpertPlan p{.layer = 1, .primary_vram_slots = 48, .ram_slots = k_experts};
    SEPPIA_TEST_EQ(expert_slots(p, 1, 8), 48);
    SEPPIA_TEST_THROWS(expert_slots(p, 2, 8), std::invalid_argument);
    p.primary_vram_slots = 47;
    SEPPIA_TEST_THROWS(expert_slots(p, 1, 8), std::invalid_argument);
    p.primary_vram_slots = 6;
    SEPPIA_TEST_EQ(expert_slots(p, 1, 1), 6);
    p.ram_slots = 127;
    SEPPIA_TEST_THROWS(expert_slots(p, 1, 1), std::invalid_argument);
    p.ram_slots = k_experts;
    SEPPIA_TEST_EQ(expert_slots(p, 1, 1), 6);
    SEPPIA_TEST_EQ(expert_slots(p, 1, 1), 6);
    p.ram_slots = k_experts - 1;
    SEPPIA_TEST_THROWS(expert_slots(p, 1, 1), std::invalid_argument);
    SEPPIA_TEST_THROWS(expert_slots(p, 1, 1), std::invalid_argument);
    p.ram_slots = 0;
    SEPPIA_TEST_THROWS(expert_slots(p, 1, 1), std::invalid_argument);
    p.primary_vram_slots = 128;
    p.ram_slots = 0;
    SEPPIA_TEST_EQ(expert_slots(p, 1, 8), k_experts);
    p.is_elastic = true;
    SEPPIA_TEST_THROWS(expert_slots(p, 1, 8), std::invalid_argument);
    const MatrixLayout m{.inputs = k_hidden, .outputs = k_padded_inter, .tile_words = 40};
    SEPPIA_TEST_EQ(m.bytes() * 2, 6469632u);
}

void test_trellis() {
    uint32_t word = 0x83dcd12du;
    checkpoint::TensorInfo scalar{};
    scalar.storage = weights::Storage::i32;
    scalar.bytes = sizeof(word);
    scalar.data = reinterpret_cast<const std::byte*>(&word);
    model::check_mul1_multiplier(scalar);
    word ^= 1;
    SEPPIA_TEST_THROWS(model::check_mul1_multiplier(scalar), std::invalid_argument);
    word ^= 1;
    scalar.shape = {1};
    SEPPIA_TEST_THROWS(model::check_mul1_multiplier(scalar), std::invalid_argument);
    scalar.shape.clear();
    scalar.bytes = 3;
    SEPPIA_TEST_THROWS(model::check_mul1_multiplier(scalar), std::invalid_argument);
    scalar.bytes = 4;
    scalar.data = nullptr;
    SEPPIA_TEST_THROWS(model::check_mul1_multiplier(scalar), std::invalid_argument);
    checkpoint::TensorInfo tensor{};
    tensor.storage = weights::Storage::i16;
    for (int size : {56, 64, 80, 128}) {
        tensor.shape = {168, 120, size};
        tensor.bytes = 168u * 120u * size * 2;
        SEPPIA_TEST_EQ(model::mul1_tile_words(tensor, 2688, 1920), size / 2);
        SEPPIA_TEST_THROWS(model::mul1_tile_words(tensor, 2688, 1856), std::invalid_argument);
        SEPPIA_TEST_THROWS(model::mul1_tile_words(tensor, 1920, 2688), std::invalid_argument);
        tensor.bytes -= 2;
        SEPPIA_TEST_THROWS(model::mul1_tile_words(tensor, 2688, 1920), std::invalid_argument);
    }
    tensor.shape = {168, 120, 72};
    tensor.bytes = 168u * 120u * 72u * 2;
    SEPPIA_TEST_THROWS(model::mul1_tile_words(tensor, 2688, 1920), std::invalid_argument);
}

}  // namespace

int main() {
    return seppia::test::run("models_nemotronh", [] {
        test_probe();
        test_configure();
        test_drafter();
        test_placement();
        test_trellis();
    });
}
