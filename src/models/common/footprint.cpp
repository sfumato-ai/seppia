#include "models/common/footprint.h"

#include <algorithm>

namespace seppia::models {

kv::Format resolve_default_kv_format(const gpu::Facts& facts, const mem::Profile& profile,
                                     std::uint64_t supported_kv_mask) noexcept {
    const bool has_fp8 = facts.cc_major > 0
                             ? facts.has_fp8
                             : (profile.precision.kv == kv::Format::fp8 ||
                                profile.precision.dense == weights::QuantFormat::fp8 ||
                                profile.precision.dense == weights::QuantFormat::mxfp8);
    if (has_fp8 && (supported_kv_mask & kv::format_bit(kv::Format::fp8)) != 0u) {
        return kv::Format::fp8;
    }
    if ((supported_kv_mask & kv::format_bit(kv::Format::int8)) != 0u) return kv::Format::int8;
    if ((supported_kv_mask & kv::format_bit(kv::Format::bf16)) != 0u) return kv::Format::bf16;
    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        const auto fmt = static_cast<kv::Format>(i);
        if ((supported_kv_mask & kv::format_bit(fmt)) != 0u) return fmt;
    }
    return kv::Format::fp8;
}

void finalize_family_footprint(mem::ModelFootprint& fp, const FamilyFootprintSpec& spec,
                               const FootprintProbeInput& in) noexcept {
    const ModelConfig& cfg = in.config;
    if (fp.num_layers <= 0) fp.num_layers = cfg.num_layers;
    const kv::Format default_kv = spec.force_default_kv.value_or(
        resolve_default_kv_format(in.facts, in.profile, spec.supported_kv_mask));
    const int full_layers =
        spec.full_layers >= 0 ? spec.full_layers : cfg.effective_full_visits();

    const bool is_mla = spec.kv_layout == KvLayoutKind::mla;
    if (is_mla) {
        fill_mla_kv_footprints(cfg, fp, default_kv, true, spec.extra_kv_bytes_per_token,
                               spec.supported_kv_mask, full_layers);
    } else {
        fill_gqa_kv_footprints(cfg, fp, default_kv, true, spec.extra_kv_bytes_per_token,
                               spec.supported_kv_mask, full_layers, spec.page_tokens,
                               spec.extra_kv_bytes_per_page,
                               spec.kv_layout == KvLayoutKind::gqa_qsa);
    }
    fp.default_kv_format = default_kv;
    fp.prefer_default_kv_format = spec.prefer_default_kv;

    const std::size_t layers_u = static_cast<std::size_t>(std::max(0, full_layers));
    const std::size_t sampler_slot = nn::sampler_per_slot_state_bytes(cfg.vocab_size);
    const std::size_t sampler_verify = nn::sampler_per_verify_row_bytes(cfg.vocab_size);
    const std::size_t base_slot =
        spec.base_slot_state_bytes > 0 ? spec.base_slot_state_bytes : fp.bytes_per_slot_state;
    const std::size_t default_verify =
        spec.family_verify_row_bytes > 0
            ? spec.family_verify_row_bytes
            : static_cast<std::size_t>(std::max(0, cfg.vocab_size)) * sizeof(float);

    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        const auto fmt = static_cast<kv::Format>(i);
        fp.kv_fallback[i] = default_kv;
        if ((spec.supported_kv_mask & kv::format_bit(fmt)) == 0u) {
            fp.kv_by_format[i] = mem::KvFormatFootprint{};
            continue;
        }
        auto& kv_fp = fp.kv_by_format[i];
        const bool sealed = kv::is_sealed(fmt);
        const std::size_t seal_ckpt =
            (!is_mla && sealed) ? seal_slot_state_bytes(cfg, layers_u) : std::size_t{0};
        const bool has_ckpt = spec.family_has_checkpoints || (!is_mla && sealed);
        const std::size_t ckpt_bytes =
            has_ckpt ? mem::sat_add(spec.family_checkpoint_bytes, seal_ckpt) : std::size_t{0};
        kv_fp.has_slot_checkpoints = has_ckpt;
        kv_fp.bytes_per_checkpoint = ckpt_bytes;
        kv_fp.bytes_per_slot_state =
            mem::sat_add(std::max(base_slot, ckpt_bytes), sampler_slot);
        kv_fp.bytes_per_verify_row = mem::sat_add(
            mem::sat_add(default_verify, sealed ? spec.seal_verify_row_extra_bytes : 0u),
            sampler_verify);
        kv_fp.fixed_bytes = mem::sat_add(
            kv_fp.fixed_bytes,
            mem::sat_add(spec.base_fixed_bytes, sealed ? spec.seal_fixed_extra_bytes : 0u));
        kv_fp.vmm_grow_chunk_bytes = spec.vmm_grow_chunk_bytes;
    }

    const kv::Format probe_kv_fmt =
        ((spec.supported_kv_mask & kv::format_bit(in.profile.precision.kv)) != 0u)
            ? in.profile.precision.kv
            : default_kv;
    const auto& probe_kv = fp.kv_by_format[static_cast<std::size_t>(probe_kv_fmt)];
    fp.has_slot_checkpoints = probe_kv.has_slot_checkpoints.value_or(false);
    fp.bytes_per_checkpoint = probe_kv.bytes_per_checkpoint;
    fp.bytes_per_slot_state = probe_kv.bytes_per_slot_state;
    fp.bytes_per_verify_row = probe_kv.bytes_per_verify_row;
    if (spec.min_prefill_chunk_tokens > 0) fp.min_prefill_chunk_tokens = spec.min_prefill_chunk_tokens;
    if (spec.min_verify_rows > 0) fp.min_verify_rows = spec.min_verify_rows;
    if (fp.has_exl3_split_gu_moe && cfg.experts > 0 && cfg.top_k > 0 && cfg.hidden > 0) {
        const auto plane_bytes = [&](int chunk) noexcept -> std::size_t {
            if (chunk <= 0) return 0;
            const std::size_t pairs =
                mem::sat_mul(static_cast<std::size_t>(chunk), static_cast<std::size_t>(cfg.top_k));
            const std::size_t raw = mem::sat_mul(
                pairs, mem::sat_mul(static_cast<std::size_t>(cfg.hidden), sizeof(uint16_t)));
            return mem::align_up_sat(raw, std::size_t{256});
        };
        const int min_chunk = fp.min_prefill_chunk_tokens > 0 ? fp.min_prefill_chunk_tokens
                                                              : fp.max_prefill_chunk_tokens;
        const int max_chunk = fp.max_prefill_chunk_tokens;
        fp.prefill.minimum_bytes = mem::sat_add(fp.prefill.minimum_bytes, plane_bytes(min_chunk));
        fp.prefill.preferred_bytes = std::max(
            fp.prefill.minimum_bytes,
            mem::sat_add(fp.prefill.preferred_bytes, plane_bytes(max_chunk)));
    }
}

}  // namespace seppia::models
