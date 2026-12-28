#include "vision/image.h"

#include <cstddef>
#include <cstdlib>
#include <limits>

namespace seppia::vision::detail {
namespace {

struct alignas(std::max_align_t) StbiAllocHeader {
    std::size_t size = 0;
};

constexpr std::size_t k_stbi_header_bytes = sizeof(StbiAllocHeader);

struct StbiBudgetState {
    std::size_t limit_bytes = 0;
    std::size_t live_bytes = 0;
    bool exceeded = false;
};

thread_local StbiBudgetState t_stbi_budget{};

void* stbi_budget_malloc(std::size_t sz) noexcept {
    if (sz == 0) sz = 1;
    if (sz > std::numeric_limits<std::size_t>::max() - k_stbi_header_bytes) {
        t_stbi_budget.exceeded = true;
        return nullptr;
    }
    if (t_stbi_budget.limit_bytes > 0 &&
        (sz > t_stbi_budget.limit_bytes ||
         t_stbi_budget.live_bytes > t_stbi_budget.limit_bytes - sz)) {
        t_stbi_budget.exceeded = true;
        return nullptr;
    }
    auto* hdr = static_cast<StbiAllocHeader*>(std::malloc(k_stbi_header_bytes + sz));
    if (hdr == nullptr) return nullptr;
    hdr->size = sz;
    t_stbi_budget.live_bytes += sz;
    return static_cast<void*>(hdr + 1);
}

void stbi_budget_free(void* ptr) noexcept {
    if (ptr == nullptr) return;
    auto* hdr = static_cast<StbiAllocHeader*>(ptr) - 1;
    const std::size_t sz = hdr->size;
    t_stbi_budget.live_bytes =
        t_stbi_budget.live_bytes >= sz ? (t_stbi_budget.live_bytes - sz) : 0;
    std::free(hdr);
}

void* stbi_budget_realloc_sized(void* ptr, std::size_t /*oldsz*/, std::size_t newsz) noexcept {
    if (ptr == nullptr) return stbi_budget_malloc(newsz);
    if (newsz == 0) {
        stbi_budget_free(ptr);
        return nullptr;
    }
    if (newsz > std::numeric_limits<std::size_t>::max() - k_stbi_header_bytes) {
        t_stbi_budget.exceeded = true;
        return nullptr;
    }
    auto* old_hdr = static_cast<StbiAllocHeader*>(ptr) - 1;
    const std::size_t old_sz = old_hdr->size;
    if (t_stbi_budget.limit_bytes > 0 && newsz > old_sz) {
        const std::size_t delta = newsz - old_sz;
        if (delta > t_stbi_budget.limit_bytes ||
            t_stbi_budget.live_bytes > t_stbi_budget.limit_bytes - delta) {
            t_stbi_budget.exceeded = true;
            return nullptr;
        }
    }
    auto* new_hdr =
        static_cast<StbiAllocHeader*>(std::realloc(old_hdr, k_stbi_header_bytes + newsz));
    if (new_hdr == nullptr) return nullptr;
    new_hdr->size = newsz;
    if (newsz >= old_sz) {
        t_stbi_budget.live_bytes += (newsz - old_sz);
    } else {
        const std::size_t shrink = old_sz - newsz;
        t_stbi_budget.live_bytes =
            t_stbi_budget.live_bytes >= shrink ? (t_stbi_budget.live_bytes - shrink) : 0;
    }
    return static_cast<void*>(new_hdr + 1);
}

}  // namespace
}  // namespace seppia::vision::detail

namespace seppia::vision {

DecodeScope::DecodeScope(std::size_t limit_bytes) noexcept
    : prev_limit_bytes_(detail::t_stbi_budget.limit_bytes),
      prev_live_bytes_(detail::t_stbi_budget.live_bytes),
      prev_exceeded_(detail::t_stbi_budget.exceeded) {
    detail::t_stbi_budget.limit_bytes = limit_bytes;
    detail::t_stbi_budget.live_bytes = 0;
    detail::t_stbi_budget.exceeded = false;
}

DecodeScope::~DecodeScope() noexcept {
    detail::t_stbi_budget.limit_bytes = prev_limit_bytes_;
    detail::t_stbi_budget.live_bytes = prev_live_bytes_;
    detail::t_stbi_budget.exceeded = prev_exceeded_;
}

bool DecodeScope::exceeded() const noexcept { return detail::t_stbi_budget.exceeded; }

}  // namespace seppia::vision

#define STBI_MALLOC(sz) seppia::vision::detail::stbi_budget_malloc(sz)
#define STBI_REALLOC_SIZED(p, oldsz, newsz) \
    seppia::vision::detail::stbi_budget_realloc_sized(p, oldsz, newsz)
#define STBI_FREE(p) seppia::vision::detail::stbi_budget_free(p)
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_GIF
#define STBI_ONLY_BMP
#define STBI_NO_STDIO
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#define STBI_FAILURE_USERMSG
#define STBI_MAX_DIMENSIONS 16384

#if defined(_MSC_VER)
#pragma warning(push, 0)
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#endif
#include <stb/stb_image.h>
#if defined(_MSC_VER)
#pragma warning(pop)
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
