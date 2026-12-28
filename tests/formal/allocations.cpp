#include "cuda/arena.h"
#include "cuda/check.h"
#include "cuda/heap.h"
#include "core/layout.h"
#include "cuda/buffer.h"
#include "core/os.h"
#include "cuda/stream.h"
#include "cuda/uploader.h"
#include "models/inkling2/internal.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <utility>

namespace {

using namespace seppia;

void exercise_state(std::size_t granule_bytes, Stream stream) {
    models::inkling2::State state;
    state.kv.format = kv::Format::k8v4;
    state.slots.max_slots = 2;
    state.slots.checkpoint_slots = 1;
    state.reallocate_fixed(state.slots.max_slots + state.slots.checkpoint_slots, stream);
    state.reset_slot_recurrent_state(state.slots.max_slots, stream);
    state.kv.max_ctx = static_cast<int>(granule_bytes / 1024) + 1;
    state.map_ctx(state.kv.max_ctx, stream);
    state.shrink_ctx(16, stream);
    state.map_ctx(state.kv.max_ctx, stream);
    cuda::sync_setup(stream);
}

void transfer_backing(std::size_t granule_bytes, Stream stream) {
    cuda::Heap source;
    cuda::Heap recipient;
    source.reserve(5 * granule_bytes - 1);
    source.grow(4 * granule_bytes + 1, 2 * granule_bytes);
    recipient.reserve(4 * granule_bytes);
    recipient.grow(1);
    auto* tail = static_cast<std::byte*>(source.base()) + 2 * granule_bytes;
    CUDA_CHECK(cudaMemsetAsync(tail, 0x7d, 1, stream));
    CUDA_CHECK(cudaMemsetAsync(tail + 2 * granule_bytes, 0x3e, 1, stream));
    cuda::sync_setup(stream);
    auto chunks = source.detach_tail_chunks(2 * granule_bytes, 3 * granule_bytes);
    auto fallback = cuda::Heap::make_fallback();
    CUDA_CHECK(cudaMemsetAsync(fallback.alloc(1), 6, 1, stream));
    CUDA_CHECK(cudaMemsetAsync(fallback.alloc(1), 7, 1, stream));
    recipient.attach_tail_chunks(std::move(chunks));
    const auto* received = static_cast<std::byte*>(recipient.base()) + granule_bytes;
    std::array<std::byte, 2> values{};
    CUDA_CHECK(cudaMemcpyAsync(&values[0], received, 1, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&values[1], received + 2 * granule_bytes, 1, cudaMemcpyDeviceToHost,
                               stream));
    cuda::sync_download(stream);
    if (values[0] != std::byte{0x7d} || values[1] != std::byte{0x3e}) {
        throw std::runtime_error("lost transferred VMM backing");
    }
}

void exercise_upload(const std::filesystem::path& path, Stream stream) {
    const auto page = os::page_size_bytes();
    const std::array slots{layout::Slot{4 * page, 0, 1}, layout::Slot{2 * page, 2, 3},
                           layout::Slot{page + 13, 0, 3}};
    const auto placement = layout::pack_slots(slots);
    cuda::Arena arena;
    arena.resize(placement);
    CUDA_CHECK(cudaMemsetAsync(arena.at(placement.offsets[0]), 1, slots[0].bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(arena.at(placement.offsets[2]), 2, slots[2].bytes, stream));
    cuda::sync_setup(stream);
    CUDA_CHECK(cudaMemsetAsync(arena.at(placement.offsets[1]), 3, slots[1].bytes, stream));

    auto fallback = cuda::Heap::make_fallback();
    fallback.reserve(3 * page + 1);
    CUDA_CHECK(cudaMemsetAsync(fallback.alloc(page + 1), 4, page + 1, stream));
    void* dst = fallback.alloc(page);
    auto source = cuda::PinnedHost::unpinned(3 * page + 1);
    if (!source.pin(page + 1, page) || !source.pin(page + 1, page)) {
        throw std::runtime_error("partial pin failed");
    }
    source.unpin();
    if (!source.pin(0, source.bytes())) throw std::runtime_error("full pin failed");
    for (std::size_t i = 0; i < page; ++i) source.data()[i] = std::byte(i % 251);
    cuda::MappedHost mapped(2 * page);
    CUDA_CHECK(cudaMemsetAsync(mapped.device_ptr(), 5, page, stream));
    cuda::sync_setup(stream);
    if (static_cast<std::byte*>(mapped.data())[0] != std::byte{5}) {
        throw std::runtime_error("UVA alias does not refer to mapped storage");
    }

    os::DirectWriter file(path, 2 * page);
    file.write_at(page, source.data(), page);
    file.truncate_and_close(2 * page - 7);
    os::MappedFile view(path);
    if (view.size() != 2 * page - 7 || !view.data() ||
        std::memcmp(view.data() + page, source.data(), page - 7) != 0) {
        throw std::runtime_error("mapped source differs from disk payload");
    }
    const std::array slices{cuda::UploadSlice{&view, page, page - 7, dst}};
    cuda::Uploader uploader(256 * 1024, 1);
    uploader.upload(slices, stream);
    CUDA_CHECK(cudaMemcpyAsync(mapped.data(), dst, page - 7, cudaMemcpyDeviceToHost, stream));
    cuda::sync_download(stream);
    if (std::memcmp(mapped.data(), source.data(), page - 7) != 0) {
        throw std::runtime_error("upload differs from disk payload");
    }
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc != 2) throw std::invalid_argument("expected an unused scratch file path");
    std::puts("trace begin");
    auto stream = seppia::cuda::OwnedStream::create();
    const auto granule = seppia::cuda::vmm_granularity_bytes();
    if (!granule) throw std::runtime_error("allocation parity requires CUDA VMM");
    exercise_state(granule, stream.get());
    transfer_backing(granule, stream.get());
    exercise_upload(argv[1], stream.get());
    stream.reset();
    std::puts("trace end");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
