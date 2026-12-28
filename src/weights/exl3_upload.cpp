#include "weights/exl3_upload.h"

#include "core/check.h"
#include "core/math.h"
#include "core/os.h"
#include "cuda/check.h"
#include "kernels/dense/dense.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace seppia::weights {
namespace {

constexpr std::size_t k_stage_default_bytes = std::size_t{64} << 20;
constexpr std::size_t k_align_bytes = 256;

struct PlanePtrs {
    void* host_ptr = nullptr;
    void* dev_ptr = nullptr;
};

void upload_tensor(const checkpoint::TensorInfo& t, void* dst, cuda::Uploader& uploader,
                   Stream stream) {
    const cuda::UploadSlice slice{t.mapped, t.file_offset, t.bytes, dst,
                                  t.mapped ? nullptr : t.data};
    uploader.upload(std::span<const cuda::UploadSlice>(&slice, 1), stream);
}

void copy_to_plane(const checkpoint::TensorInfo& t, std::byte* dst, bool on_host,
                   std::vector<cuda::UploadSlice>& gpu_slices,
                   std::vector<cuda::HostReadSlice>& host_slices) {
    if (on_host) {
        host_slices.push_back(
            cuda::HostReadSlice{t.mapped, t.file_offset, t.bytes, dst, t.mapped ? nullptr : t.data});
    } else {
        gpu_slices.push_back(
            cuda::UploadSlice{t.mapped, t.file_offset, t.bytes, dst, t.mapped ? nullptr : t.data});
    }
}

PlanePtrs alloc_plane(std::size_t bytes, std::string_view tag,
                      std::vector<cuda::PinnedHost>* host_pinned, cuda::Heap& heap) {
    if (host_pinned != nullptr) {
        std::string err;
        auto pinned = cuda::try_pin(bytes, os::host_pin_headroom_bytes(), &err);
        if (!pinned) {
            throw std::runtime_error("exl3 upload: unable to pin host plane for " +
                                     std::string(tag) + ": " + err);
        }
        void* dev_ptr = pinned->device_ptr(&err);
        if (dev_ptr == nullptr) {
            throw std::runtime_error("exl3 upload: host plane not device-mapped for " +
                                     std::string(tag) + ": " + err);
        }
        host_pinned->push_back(std::move(*pinned));
        return PlanePtrs{host_pinned->back().data(), dev_ptr};
    }
    void* dev_ptr = heap.alloc(bytes, k_align_bytes);
    SEPPIA_CHECK(dev_ptr != nullptr,
                 "upload_exl3_expert_slab: gpu alloc returned null for " + std::string(tag));
    return PlanePtrs{dev_ptr, dev_ptr};
}

template <class AllocFn>
Dense upload_exl3_dense_impl(const checkpoint::Bundle& bundle, cuda::Uploader& uploader,
                             AllocFn&& alloc_gpu, Stream stream, std::string_view stem, int rows,
                             int cols, cuda::DeviceBuffer* stage, std::size_t* gpu_bytes_out) {
    const std::string s(stem);
    const checkpoint::TensorInfo& tr = bundle.require(s + ".trellis");
    const checkpoint::TensorInfo& suh = bundle.require(s + ".suh");
    const checkpoint::TensorInfo& svh = bundle.require(s + ".svh");
    Dense out = exl3_dense_layout(bundle, stem, rows, cols);
    if (out.exl3_codebook == static_cast<uint8_t>(Exl3Codebook::mcg)) {
        verify_exl3_mcg_scalar(bundle.require(s + ".mcg"), uploader, stem);
    }

    void* d_tr = alloc_gpu(tr.bytes);
    SEPPIA_CHECK(d_tr != nullptr, "upload_exl3_dense: gpu alloc returned null for " + s);
    const std::size_t aligned_need = math::align_up(tr.bytes, k_align_bytes);
    cuda::DeviceBuffer local_stage;
    void* stage_ptr = nullptr;
    if (stage != nullptr && stage->bytes() >= aligned_need) {
        stage_ptr = stage->data();
    } else {
        local_stage = cuda::DeviceBuffer(aligned_need);
        stage_ptr = local_stage.data();
    }
    upload_tensor(tr, stage_ptr, uploader, stream);
    kernels::dense::exl3_repack_strips(stage_ptr, d_tr, rows, cols, out.exl3_bits, stream);
    if (local_stage) cuda::sync_setup(stream);

    void* d_suh = alloc_gpu(suh.bytes);
    void* d_svh = alloc_gpu(svh.bytes);
    SEPPIA_CHECK(d_suh != nullptr && d_svh != nullptr,
                 "upload_exl3_dense: gpu alloc returned null for " + s + " suh/svh");
    upload_tensor(suh, d_suh, uploader, stream);
    upload_tensor(svh, d_svh, uploader, stream);

    if (gpu_bytes_out != nullptr) {
        *gpu_bytes_out += math::align_up(tr.bytes, k_align_bytes) +
                          math::align_up(suh.bytes, k_align_bytes) +
                          math::align_up(svh.bytes, k_align_bytes);
    }

    out.data = d_tr;
    out.scales = d_suh;
    out.zeros = d_svh;
    return out;
}

}  // namespace

void verify_exl3_mcg_scalar(const checkpoint::TensorInfo& mcg_ti, cuda::Uploader& uploader,
                            std::string_view stem) {
    SEPPIA_CHECK(mcg_ti.storage == Storage::i32 && mcg_ti.bytes == sizeof(uint32_t),
                 "exl3 load: mcg must be I32 scalar for " + std::string(stem));
    uint32_t val = 0;
    uploader.read_host(&val, mcg_ti.mapped, mcg_ti.file_offset, sizeof(uint32_t),
                       mcg_ti.mapped ? nullptr : mcg_ti.data);
    SEPPIA_CHECK(val == k_exl3_mcg_mult,
                 "exl3 load: unexpected mcg multiplier for " + std::string(stem));
}

Dense upload_exl3_dense(const checkpoint::Bundle& bundle, cuda::Uploader& uploader,
                        cuda::Heap& heap, Stream stream, std::string_view stem, int rows, int cols,
                        cuda::DeviceBuffer* stage, std::size_t* gpu_bytes_out) {
    return upload_exl3_dense_impl(
        bundle, uploader, [&](std::size_t bytes) { return heap.alloc(bytes, k_align_bytes); },
        stream, stem, rows, cols, stage, gpu_bytes_out);
}

Dense upload_exl3_dense(const checkpoint::Bundle& bundle, cuda::Uploader& uploader, Bump& dst_bump,
                        Stream stream, std::string_view stem, int rows, int cols,
                        cuda::DeviceBuffer* stage, std::size_t* gpu_bytes_out) {
    return upload_exl3_dense_impl(
        bundle, uploader,
        [&](std::size_t bytes) { return dst_bump.alloc<std::byte>(bytes, k_align_bytes); }, stream,
        stem, rows, cols, stage, gpu_bytes_out);
}

Expert upload_exl3_expert_slab(const checkpoint::Bundle& bundle, cuda::Uploader& uploader,
                               cuda::Heap& heap, Stream stream, const Exl3ExpertSlabRequest& req,
                               cuda::DeviceBuffer* stage, std::size_t* gpu_bytes_out) {
    SEPPIA_CHECK(req.num_experts > 0 && req.inter > 0 && req.hidden > 0,
                 "upload_exl3_expert_slab: invalid MoE dims");
    SEPPIA_CHECK((req.inter % 128) == 0 && (req.hidden % 128) == 0,
                 "upload_exl3_expert_slab: inter and hidden must be multiples of 128");
    const bool on_host = (req.host_pinned != nullptr);
    const bool gated = !req.gate_name.empty();
    const std::size_t w13_halves = gated ? 2u : 1u;
    const std::string pfx(req.prefix);
    const std::string e0_pfx = pfx + "0.";
    const std::string up0 = e0_pfx + std::string(req.up_name);
    const std::string dn0 = e0_pfx + std::string(req.down_name);

    const checkpoint::TensorInfo& tu0 = bundle.require(up0 + ".trellis");
    const checkpoint::TensorInfo& td0 = bundle.require(dn0 + ".trellis");
    const int w13_bits = parse_exl3_trellis_bits(tu0, req.inter, req.hidden, up0);
    const int w2_bits = parse_exl3_trellis_bits(td0, req.hidden, req.inter, dn0);
    SEPPIA_CHECK(is_supported_exl3_moe_bits(w13_bits) && is_supported_exl3_moe_bits(w2_bits),
                 "upload_exl3_expert_slab: unsupported MoE bitrate (w13=" +
                     std::to_string(w13_bits) + ", w2=" + std::to_string(w2_bits) + ")");
    const Exl3Codebook cb = detect_exl3_codebook(bundle, up0);
    if (cb == Exl3Codebook::mcg) {
        verify_exl3_mcg_scalar(bundle.require(up0 + ".mcg"), uploader, up0);
    }

    const std::size_t e_cnt = static_cast<std::size_t>(req.num_experts);
    const std::size_t gu_tr_b = tu0.bytes;
    const std::size_t dn_tr_b = td0.bytes;
    const std::size_t gu_suh_b = static_cast<std::size_t>(req.hidden) * sizeof(uint16_t);
    const std::size_t gu_svh_b = static_cast<std::size_t>(req.inter) * sizeof(uint16_t);
    const std::size_t dn_suh_b = static_cast<std::size_t>(req.inter) * sizeof(uint16_t);
    const std::size_t dn_svh_b = static_cast<std::size_t>(req.hidden) * sizeof(uint16_t);

    const std::size_t w13_total_b = e_cnt * w13_halves * gu_tr_b;
    const std::size_t w13_svh_total_b = e_cnt * w13_halves * gu_svh_b;
    const std::size_t w2_total_b = e_cnt * dn_tr_b;
    const std::size_t w2_suh_total_b = e_cnt * dn_suh_b;
    const std::size_t w2_svh_total_b = e_cnt * dn_svh_b;

    const PlanePtrs w13_p = alloc_plane(w13_total_b, pfx + "w13", req.host_pinned, heap);
    const PlanePtrs w13_svh_p =
        alloc_plane(w13_svh_total_b, pfx + "w13.svh", req.host_pinned, heap);
    const PlanePtrs w2_p = alloc_plane(w2_total_b, pfx + "w2", req.host_pinned, heap);
    const PlanePtrs w2_suh_p = alloc_plane(w2_suh_total_b, pfx + "w2.suh", req.host_pinned, heap);
    const PlanePtrs w2_svh_p = alloc_plane(w2_svh_total_b, pfx + "w2.svh", req.host_pinned, heap);

    std::vector<const checkpoint::TensorInfo*> w13_trs;
    w13_trs.reserve(e_cnt * w13_halves);
    std::vector<const checkpoint::TensorInfo*> w2_trs;
    w2_trs.reserve(e_cnt);
    std::vector<cuda::UploadSlice> gpu_slices;
    std::vector<cuda::HostReadSlice> host_slices;
    std::vector<std::byte> suh_buf(e_cnt * w13_halves * gu_suh_b);
    std::vector<cuda::HostReadSlice> suh_reads;
    suh_reads.reserve(e_cnt * w13_halves);

    auto* w13_svh_dst = static_cast<std::byte*>(w13_svh_p.host_ptr);
    auto* w2_suh_dst = static_cast<std::byte*>(w2_suh_p.host_ptr);
    auto* w2_svh_dst = static_cast<std::byte*>(w2_svh_p.host_ptr);

    for (int e = 0; e < req.num_experts; ++e) {
        const std::string ep = pfx + std::to_string(e) + ".";
        const auto ei = static_cast<std::size_t>(e);
        if (gated) {
            const std::string gp = ep + std::string(req.gate_name);
            const checkpoint::TensorInfo& tg = bundle.require(gp + ".trellis");
            const checkpoint::TensorInfo& sg_in = bundle.require(gp + ".suh");
            const checkpoint::TensorInfo& sg_out = bundle.require(gp + ".svh");
            SEPPIA_CHECK(parse_exl3_trellis_bits(tg, req.inter, req.hidden, gp) == w13_bits,
                         "upload_exl3_expert_slab: mixed gate bitrate at " + gp);
            check_exl3_vec(sg_in, req.hidden, gp + ".suh");
            check_exl3_vec(sg_out, req.inter, gp + ".svh");
            SEPPIA_CHECK(detect_exl3_codebook(bundle, gp) == cb,
                         "upload_exl3_expert_slab: mixed codebook at " + gp);
            w13_trs.push_back(&tg);
            copy_to_plane(sg_out, w13_svh_dst + (2u * ei) * gu_svh_b, on_host, gpu_slices,
                          host_slices);
            suh_reads.push_back(cuda::HostReadSlice{
                sg_in.mapped, sg_in.file_offset, gu_suh_b, suh_buf.data() + (2u * ei) * gu_suh_b,
                sg_in.mapped ? nullptr : sg_in.data});
        }
        const std::string up = ep + std::string(req.up_name);
        const std::string dp = ep + std::string(req.down_name);
        const checkpoint::TensorInfo& tu = bundle.require(up + ".trellis");
        const checkpoint::TensorInfo& su_in = bundle.require(up + ".suh");
        const checkpoint::TensorInfo& su_out = bundle.require(up + ".svh");
        const checkpoint::TensorInfo& td = bundle.require(dp + ".trellis");
        const checkpoint::TensorInfo& sd_in = bundle.require(dp + ".suh");
        const checkpoint::TensorInfo& sd_out = bundle.require(dp + ".svh");
        SEPPIA_CHECK(parse_exl3_trellis_bits(tu, req.inter, req.hidden, up) == w13_bits,
                     "upload_exl3_expert_slab: mixed up bitrate at " + up);
        SEPPIA_CHECK(parse_exl3_trellis_bits(td, req.hidden, req.inter, dp) == w2_bits,
                     "upload_exl3_expert_slab: mixed down bitrate at " + dp);
        check_exl3_vec(su_in, req.hidden, up + ".suh");
        check_exl3_vec(su_out, req.inter, up + ".svh");
        check_exl3_vec(sd_in, req.inter, dp + ".suh");
        check_exl3_vec(sd_out, req.hidden, dp + ".svh");
        SEPPIA_CHECK(detect_exl3_codebook(bundle, up) == cb &&
                         detect_exl3_codebook(bundle, dp) == cb,
                     "upload_exl3_expert_slab: mixed codebook at " + ep);

        const std::size_t up_slot = gated ? (2u * ei + 1u) : ei;
        w13_trs.push_back(&tu);
        w2_trs.push_back(&td);
        copy_to_plane(su_out, w13_svh_dst + up_slot * gu_svh_b, on_host, gpu_slices, host_slices);
        copy_to_plane(sd_in, w2_suh_dst + ei * dn_suh_b, on_host, gpu_slices, host_slices);
        copy_to_plane(sd_out, w2_svh_dst + ei * dn_svh_b, on_host, gpu_slices, host_slices);
        suh_reads.push_back(cuda::HostReadSlice{
            su_in.mapped, su_in.file_offset, gu_suh_b, suh_buf.data() + up_slot * gu_suh_b,
            su_in.mapped ? nullptr : su_in.data});
    }

    if (!gpu_slices.empty()) uploader.upload(gpu_slices, stream);
    if (!host_slices.empty()) uploader.read_host_batch(host_slices);
    uploader.read_host_batch(suh_reads);

    const std::size_t min_stage = std::max(w13_halves * gu_tr_b, dn_tr_b);
    const std::size_t stage_bytes =
        math::align_up(std::max(k_stage_default_bytes, min_stage), k_align_bytes);
    cuda::DeviceBuffer local_stage;
    void* stage_ptr = nullptr;
    std::size_t stage_cap = 0;
    if (stage != nullptr && stage->bytes() >= min_stage) {
        stage_ptr = stage->data();
        stage_cap = stage->bytes();
    } else {
        local_stage = cuda::DeviceBuffer(stage_bytes);
        stage_ptr = local_stage.data();
        stage_cap = local_stage.bytes();
    }

    auto* stage_base = static_cast<std::byte*>(stage_ptr);
    auto repack_list = [&](const std::vector<const checkpoint::TensorInfo*>& list, void* dev_dst,
                           std::size_t elem_bytes, int rows, int cols, int bits) {
        const std::size_t max_chunk = std::max<std::size_t>(1u, stage_cap / elem_bytes);
        auto* dst_b = static_cast<std::byte*>(dev_dst);
        std::vector<cuda::UploadSlice> chunk_slices;
        for (std::size_t i0 = 0; i0 < list.size(); i0 += max_chunk) {
            const std::size_t count = std::min(max_chunk, list.size() - i0);
            chunk_slices.clear();
            chunk_slices.reserve(count);
            for (std::size_t k = 0; k < count; ++k) {
                const checkpoint::TensorInfo& t = *list[i0 + k];
                chunk_slices.push_back(cuda::UploadSlice{t.mapped, t.file_offset, t.bytes,
                                                         stage_base + k * elem_bytes,
                                                         t.mapped ? nullptr : t.data});
            }
            uploader.upload(chunk_slices, stream);
            kernels::dense::exl3_repack_strips_batched(stage_base, dst_b + i0 * elem_bytes,
                                                       static_cast<int>(count), rows, cols, bits,
                                                       stream);
            cuda::sync_setup(stream);
        }
    };

    repack_list(w13_trs, w13_p.dev_ptr, gu_tr_b, req.inter, req.hidden, w13_bits);
    repack_list(w2_trs, w2_p.dev_ptr, dn_tr_b, req.hidden, req.inter, w2_bits);

    bool shared_w13_suh = true;
    const std::byte* ref_suh = suh_buf.data();
    for (std::size_t i = 1; i < e_cnt * w13_halves; ++i) {
        if (std::memcmp(ref_suh, suh_buf.data() + i * gu_suh_b, gu_suh_b) != 0) {
            shared_w13_suh = false;
            break;
        }
    }

    const std::size_t w13_suh_alloc_b =
        shared_w13_suh ? gu_suh_b : (e_cnt * w13_halves * gu_suh_b);
    const PlanePtrs w13_suh_p =
        alloc_plane(w13_suh_alloc_b, pfx + "w13.suh", req.host_pinned, heap);
    if (on_host) {
        std::memcpy(w13_suh_p.host_ptr, suh_buf.data(), w13_suh_alloc_b);
    } else {
        CUDA_CHECK(cudaMemcpyAsync(w13_suh_p.dev_ptr, suh_buf.data(), w13_suh_alloc_b,
                                   cudaMemcpyHostToDevice, stream));
        cuda::sync_setup(stream);
    }

    Expert ex{};
    ex.w13 = w13_p.dev_ptr;
    ex.w13_scale = w13_suh_p.dev_ptr;
    ex.w13_svh = w13_svh_p.dev_ptr;
    ex.w2 = w2_p.dev_ptr;
    ex.w2_scale = w2_suh_p.dev_ptr;
    ex.w2_svh = w2_svh_p.dev_ptr;
    ex.w13_format = QuantFormat::exl3;
    ex.w2_format = QuantFormat::exl3;
    ex.gate_up = gated ? GateUpLayout::split : GateUpLayout::nongated;
    ex.exl3_w13_bits = static_cast<uint8_t>(w13_bits);
    ex.exl3_w2_bits = static_cast<uint8_t>(w2_bits);
    ex.exl3_codebook = static_cast<uint8_t>(cb);
    ex.exl3_flags =
        k_exl3_flag_moe_strips | (shared_w13_suh ? k_exl3_flag_shared_w13_suh : 0u);

    if (gpu_bytes_out != nullptr && !on_host) {
        *gpu_bytes_out += math::align_up(w13_total_b, k_align_bytes) +
                          math::align_up(w13_suh_alloc_b, k_align_bytes) +
                          math::align_up(w13_svh_total_b, k_align_bytes) +
                          math::align_up(w2_total_b, k_align_bytes) +
                          math::align_up(w2_suh_total_b, k_align_bytes) +
                          math::align_up(w2_svh_total_b, k_align_bytes);
    }
    return ex;
}

}  // namespace seppia::weights
