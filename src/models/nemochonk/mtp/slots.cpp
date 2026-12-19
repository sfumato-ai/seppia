#include "models/nemochonk/mtp.h"

#include "core/check.h"
#include "core/cuda_check.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace seppia::models::nemochonk {

void MtpDrafter::reset(Stream stream) {
    kv_pos_ = 0;
    ctx_tokens_.clear();
    has_last_h_ = false;
    last_propose_kv_pos_ = -1;
    if (kv_arena_.data() != nullptr && kv_total_bytes_ > 0) {
        CUDA_CHECK(cudaMemsetAsync(kv_arena_.data(), 0, kv_total_bytes_, stream));
    }
}

void MtpDrafter::reset_slot(int32_t slot_id, Stream stream) {
    if (slot_id == 0) reset(stream);
}

void MtpDrafter::retain_slot_prefix(int32_t slot_id, int prefix_tokens, Stream stream) {
    if (slot_id != 0) return;
    last_propose_kv_pos_ = -1;
    if (prefix_tokens <= 0) {
        reset(stream);
        return;
    }
    if (static_cast<int>(ctx_tokens_.size()) > prefix_tokens) {
        ctx_tokens_.resize(static_cast<std::size_t>(prefix_tokens));
    }
    kv_pos_ = std::max(0, prefix_tokens - 1);
    const State& st = rt_.state();
    if (!st.prev_chunk_last_pos.empty() && st.prev_chunk_last_pos[0] == prefix_tokens - 1 &&
        st.prev_chunk_last_h != nullptr) {
        const std::size_t row_bytes =
            static_cast<std::size_t>(rt_.config().hidden) * sizeof(uint16_t);
        CUDA_CHECK(cudaMemcpyAsync(dev_last_h_, st.prev_chunk_last_h, row_bytes,
                                   cudaMemcpyDeviceToDevice, stream));
        has_last_h_ = true;
    } else {
        has_last_h_ = false;
    }
}

void MtpDrafter::observe_slot(int32_t slot_id, int start_pos, std::span<const int32_t> tokens,
                              const uint16_t* taps_bf16_dev, Stream stream) {
    if (slot_id != 0) return;
    note_prompt(tokens, taps_bf16_dev, start_pos, stream);
}


void MtpDrafter::save_checkpoint(Stream stream) {
    if (kv_total_bytes_ > 0) {
        if (ckpt_kv_arena_.capacity_bytes() < kv_total_bytes_) {
            ckpt_kv_arena_ = cuda::Arena(kv_total_bytes_);
        }
        CUDA_CHECK(cudaMemcpyAsync(ckpt_kv_arena_.data(), kv_arena_.data(), kv_total_bytes_,
                                   cudaMemcpyDeviceToDevice, stream));
    }
    const std::size_t row_bytes =
        static_cast<std::size_t>(rt_.config().hidden) * sizeof(uint16_t);
    CUDA_CHECK(cudaMemcpyAsync(dev_ckpt_last_h_, dev_last_h_, row_bytes, cudaMemcpyDeviceToDevice,
                               stream));
    ckpt_kv_pos_ = kv_pos_;
    ckpt_tokens_ = ctx_tokens_;
    ckpt_has_last_h_ = has_last_h_;
    ckpt_last_propose_kv_pos_ = last_propose_kv_pos_;
    ckpt_last_propose_anchor_ = last_propose_anchor_;
}

void MtpDrafter::restore_checkpoint(Stream stream) {
    if (ckpt_kv_arena_.data() != nullptr && kv_total_bytes_ > 0) {
        CUDA_CHECK(cudaMemcpyAsync(kv_arena_.data(), ckpt_kv_arena_.data(), kv_total_bytes_,
                                   cudaMemcpyDeviceToDevice, stream));
    }
    const std::size_t row_bytes =
        static_cast<std::size_t>(rt_.config().hidden) * sizeof(uint16_t);
    CUDA_CHECK(cudaMemcpyAsync(dev_last_h_, dev_ckpt_last_h_, row_bytes, cudaMemcpyDeviceToDevice,
                               stream));
    kv_pos_ = ckpt_kv_pos_;
    ctx_tokens_ = ckpt_tokens_;
    has_last_h_ = ckpt_has_last_h_;
    last_propose_kv_pos_ = ckpt_last_propose_kv_pos_;
    last_propose_anchor_ = ckpt_last_propose_anchor_;
}

std::vector<ConstDeviceSpan> MtpDrafter::checkpoint_read_spans() const {
    const std::size_t row_bytes =
        static_cast<std::size_t>(rt_.config().hidden) * sizeof(uint16_t);
    return {{kv_arena_.data(), kv_total_bytes_}, {dev_last_h_, row_bytes}};
}

std::vector<DeviceSpan> MtpDrafter::checkpoint_write_spans() {
    const std::size_t row_bytes =
        static_cast<std::size_t>(rt_.config().hidden) * sizeof(uint16_t);
    return {{kv_arena_.data(), kv_total_bytes_}, {dev_last_h_, row_bytes}};
}

bool MtpDrafter::can_adopt_checkpoint(std::span<const int32_t> ctx_tokens) const noexcept {
    return static_cast<int>(ctx_tokens.size()) <= max_ctx_;
}

bool MtpDrafter::adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) {
    if (!can_adopt_checkpoint(ctx_tokens)) return false;
    ctx_tokens_.assign(ctx_tokens.begin(), ctx_tokens.end());
    kv_pos_ = std::max(0, static_cast<int>(ctx_tokens.size()) - 1);
    has_last_h_ = !ctx_tokens.empty();
    last_propose_kv_pos_ = -1;
    save_checkpoint(stream);
    return true;
}

}  // namespace seppia::models::nemochonk
