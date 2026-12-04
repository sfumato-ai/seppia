#include "nn/ctx.h"
#include "nn/norm.h"
#include "nn/tensor.h"
#include "test_support.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

using namespace seppia;

static_assert(std::is_trivially_copyable_v<nn::Tensor<__nv_bfloat16>>);
static_assert(std::is_trivially_copyable_v<nn::Tensor<const __nv_bfloat16>>);
static_assert(std::is_trivially_copyable_v<nn::Tensor<__half>>);
static_assert(std::is_trivially_copyable_v<nn::Tensor<float>>);
static_assert(!std::is_polymorphic_v<nn::Tensor<__nv_bfloat16>>);
static_assert(!std::is_polymorphic_v<nn::Tensor<float>>);

static_assert(std::is_trivially_copyable_v<nn::CodedTensor>);
static_assert(!std::is_polymorphic_v<nn::CodedTensor>);

static_assert(std::is_trivially_copyable_v<nn::Tap>);
static_assert(!std::is_polymorphic_v<nn::Tap>);
static_assert(std::is_trivially_copyable_v<nn::Workspace>);
static_assert(!std::is_polymorphic_v<nn::Workspace>);
static_assert(!std::is_polymorphic_v<nn::Ctx>);
static_assert(!std::is_polymorphic_v<nn::Ctx::Scope>);

static_assert(std::is_trivially_copyable_v<nn::RmsNorm<__nv_bfloat16, __nv_bfloat16>>);
static_assert(std::is_trivially_copyable_v<nn::RmsNorm<__nv_bfloat16, float>>);
static_assert(std::is_trivially_copyable_v<nn::RmsNorm<__half, __half>>);
static_assert(std::is_trivially_copyable_v<nn::RmsNorm<__half, float>>);
static_assert(!std::is_polymorphic_v<nn::RmsNorm<__nv_bfloat16, __nv_bfloat16>>);
static_assert(!std::is_polymorphic_v<nn::RmsNorm<__half, float>>);

static_assert(std::is_trivially_copyable_v<nn::LayerNorm<__nv_bfloat16, __nv_bfloat16>>);
static_assert(std::is_trivially_copyable_v<nn::LayerNorm<__nv_bfloat16, float>>);
static_assert(std::is_trivially_copyable_v<nn::LayerNorm<float, __nv_bfloat16>>);
static_assert(std::is_trivially_copyable_v<nn::LayerNorm<float, float>>);
static_assert(!std::is_polymorphic_v<nn::LayerNorm<__nv_bfloat16, __nv_bfloat16>>);
static_assert(!std::is_polymorphic_v<nn::LayerNorm<float, float>>);

void test_tensor_views_and_slices() {
  nn::Tensor<__nv_bfloat16> null_t{nullptr, 16, 64};
  SEPPIA_TEST_CHECK(!null_t.empty());
  SEPPIA_TEST_CHECK(!null_t.has_data());
  SEPPIA_TEST_EQ(null_t.numel(), std::size_t{1024});
  SEPPIA_TEST_EQ(null_t.bytes(), std::size_t{2048});

  const auto null_slice = null_t.slice(4, 8);
  SEPPIA_TEST_CHECK(null_slice.data == nullptr);
  SEPPIA_TEST_EQ(null_slice.rows, 8);
  SEPPIA_TEST_EQ(null_slice.cols, 64);

  const auto zero_slice = null_t.slice(16, 0);
  SEPPIA_TEST_CHECK(zero_slice.data == nullptr);
  SEPPIA_TEST_CHECK(zero_slice.empty());

  SEPPIA_TEST_THROWS((void)null_t.slice(-1, 4), std::out_of_range);
  SEPPIA_TEST_THROWS((void)null_t.slice(0, -1), std::out_of_range);
  SEPPIA_TEST_THROWS((void)null_t.slice(12, 8), std::out_of_range);
  SEPPIA_TEST_THROWS((void)null_t.slice(17, 0), std::out_of_range);
  SEPPIA_TEST_THROWS((void)null_t.slice(1, INT_MAX), std::out_of_range);

  std::vector<__nv_bfloat16> storage(16 * 64);
  nn::Tensor<__nv_bfloat16> live{storage.data(), 16, 64};
  SEPPIA_TEST_CHECK(live.has_data());
  SEPPIA_TEST_CHECK(live.row(3) == storage.data() + 3 * 64);

  const auto sub = live.slice(5, 6);
  SEPPIA_TEST_CHECK(sub.data == storage.data() + 5 * 64);
  SEPPIA_TEST_EQ(sub.rows, 6);
  SEPPIA_TEST_EQ(sub.cols, 64);

  const auto empty_sub = live.slice(5, 0);
  SEPPIA_TEST_CHECK(empty_sub.data == nullptr);
  SEPPIA_TEST_EQ(empty_sub.rows, 0);

  const auto f32_view = live.view_as<float>(16, 32);
  SEPPIA_TEST_CHECK(static_cast<const void*>(f32_view.data) == static_cast<const void*>(live.data));
  SEPPIA_TEST_EQ(f32_view.rows, 16);
  SEPPIA_TEST_EQ(f32_view.cols, 32);
  SEPPIA_TEST_EQ(f32_view.bytes(), live.bytes());

  SEPPIA_TEST_THROWS((void)live.view_as<float>(16, 33), std::invalid_argument);
  SEPPIA_TEST_THROWS((void)live.view_as<float>(-1, 32), std::invalid_argument);
  SEPPIA_TEST_THROWS((void)live.view_as<float>(16, -1), std::invalid_argument);

  const nn::Tensor<const __nv_bfloat16> const_view = live;
  SEPPIA_TEST_CHECK(const_view.data == live.data);
  SEPPIA_TEST_EQ(const_view.rows, live.rows);
  SEPPIA_TEST_EQ(const_view.cols, live.cols);
}

void test_coded_tensor() {
  alignas(16) std::byte codes[64]{};
  alignas(16) std::byte scales[16]{};
  const std::int32_t row_map[2]{0, 1};
  const weights::Dense dense{
      .data = codes,
      .scales = scales,
      .zeros = nullptr,
      .row_map = row_map,
      .rows = 2,
      .cols = 32,
      .group_elems = 32,
      .format = weights::DenseFormat::int4,
  };
  const nn::CodedTensor coded = nn::CodedTensor::from(dense);
  SEPPIA_TEST_CHECK(!coded.empty());
  SEPPIA_TEST_CHECK(coded.has_data());
  const weights::Dense roundtrip = coded.view();
  SEPPIA_TEST_CHECK(roundtrip.data == dense.data);
  SEPPIA_TEST_CHECK(roundtrip.scales == dense.scales);
  SEPPIA_TEST_CHECK(roundtrip.zeros == dense.zeros);
  SEPPIA_TEST_CHECK(roundtrip.row_map == dense.row_map);
  SEPPIA_TEST_EQ(roundtrip.rows, dense.rows);
  SEPPIA_TEST_EQ(roundtrip.cols, dense.cols);
  SEPPIA_TEST_EQ(roundtrip.group_elems, dense.group_elems);
  SEPPIA_TEST_EQ(roundtrip.format, dense.format);
}

void test_ctx_measure_and_scope_peak() {
  nn::Ctx mc = nn::Ctx::measure();
  SEPPIA_TEST_CHECK(mc.is_measuring());
  SEPPIA_TEST_EQ(mc.total_bytes(), std::size_t{0});

  const auto zero_t = mc.alloc<float>(0, 64);
  SEPPIA_TEST_CHECK(zero_t.empty());
  SEPPIA_TEST_EQ(mc.scratch.offset, std::size_t{0});

  const auto zero_ws = mc.alloc_ws(0);
  SEPPIA_TEST_CHECK(zero_ws.data == nullptr && zero_ws.bytes == 0);
  SEPPIA_TEST_EQ(mc.scratch.offset, std::size_t{0});

  {
    auto outer = mc.scope();
    const auto a = mc.alloc<__nv_bfloat16>(16, 64);
    SEPPIA_TEST_CHECK(a.data == nullptr && a.rows == 16 && a.cols == 64);
    SEPPIA_TEST_EQ(mc.scratch.offset, std::size_t{2048});

    {
      auto branch_a = mc.scope();
      const auto b = mc.alloc<float>(32, 64);
      SEPPIA_TEST_CHECK(b.data == nullptr);
      SEPPIA_TEST_EQ(mc.scratch.offset, std::size_t{2048 + 8192});
    }
    SEPPIA_TEST_EQ(mc.scratch.offset, std::size_t{2048});

    {
      auto branch_b = mc.scope();
      const auto ws = mc.alloc_ws(1000);
      SEPPIA_TEST_CHECK(ws.data == nullptr && ws.bytes == 1000);
      SEPPIA_TEST_EQ(mc.scratch.offset, std::size_t{2048 + 1000});
    }
    SEPPIA_TEST_EQ(mc.scratch.offset, std::size_t{2048});
  }

  SEPPIA_TEST_EQ(mc.scratch.offset, std::size_t{0});
  SEPPIA_TEST_EQ(mc.peak_bytes, std::size_t{2048 + 8192});
  SEPPIA_TEST_EQ(mc.total_bytes(), std::size_t{10240});
  SEPPIA_TEST_EQ(mc.total_bytes(4096), std::size_t{12288});
}

void test_ctx_over_pointers_and_lifo() {
  SEPPIA_TEST_THROWS((void)nn::Ctx::over(nullptr, 1024, nullptr), std::invalid_argument);

  alignas(256) std::byte buf[4096]{};
  nn::Ctx c = nn::Ctx::over(buf, sizeof(buf), nullptr);
  SEPPIA_TEST_CHECK(!c.is_measuring());

  const auto a = c.alloc<float>(1, 3);
  SEPPIA_TEST_CHECK(reinterpret_cast<std::byte*>(a.data) == buf);
  SEPPIA_TEST_EQ(c.scratch.offset, std::size_t{12});

  std::byte* reused_ptr = nullptr;
  {
    auto s = c.scope();
    const auto b = c.alloc<float>(1, 10);
    reused_ptr = reinterpret_cast<std::byte*>(b.data);
    SEPPIA_TEST_CHECK(reused_ptr == buf + 256);
    SEPPIA_TEST_EQ(c.scratch.offset, std::size_t{256 + 40});
  }
  SEPPIA_TEST_EQ(c.scratch.offset, std::size_t{12});

  {
    auto s1 = c.scope();
    auto s2 = std::move(s1);
    const auto b2 = c.alloc<std::byte>(1, 100);
    SEPPIA_TEST_CHECK(b2.data == reused_ptr);
    s2.rewind();
    SEPPIA_TEST_EQ(c.scratch.offset, std::size_t{12});
  }

  {
    auto s1 = c.scope();
    (void)c.alloc<__nv_bfloat16>(8, 64);
    auto s2 = c.scope();
    (void)c.alloc<__nv_bfloat16>(8, 64);
    s1.rewind();
    SEPPIA_TEST_THROWS(s2.rewind(), std::logic_error);
  }

  SEPPIA_TEST_THROWS((void)c.alloc_ws(8192), std::runtime_error);
}

void test_tap_and_measuring_ops() {
  struct Record {
    int slot = -1;
    int rows = -1;
    int row_begin = -1;
    int calls = 0;
  };
  Record rec{};
  const nn::Tap tap{
      [](void* p, int slot, const __nv_bfloat16*, int rows, int row_begin, cudaStream_t) {
        auto* r = static_cast<Record*>(p);
        r->slot = slot;
        r->rows = rows;
        r->row_begin = row_begin;
        ++r->calls;
      },
      &rec,
      10,
  };
  SEPPIA_TEST_CHECK(tap.active());
  const nn::Tap shifted = tap.shift(5);
  shifted.emit(2, nn::Tensor<const __nv_bfloat16>{nullptr, 7, 16}, 3, nullptr);
  SEPPIA_TEST_EQ(rec.calls, 1);
  SEPPIA_TEST_EQ(rec.slot, 17);
  SEPPIA_TEST_EQ(rec.rows, 7);
  SEPPIA_TEST_EQ(rec.row_begin, 3);

  const nn::Tap inactive{};
  SEPPIA_TEST_CHECK(!inactive.active());
  inactive.emit(0, nn::Tensor<const __nv_bfloat16>{nullptr, 4, 4}, 0, nullptr);

  nn::Ctx mc = nn::Ctx::measure();
  const nn::Tensor<__nv_bfloat16> x{nullptr, 8, 64};
  const auto y1 = nn::RmsNorm<__nv_bfloat16>{nullptr, 1e-6f}(mc, x);
  const auto y2 = nn::LayerNorm<__nv_bfloat16>{nullptr, nullptr, 1e-5f}(mc, x);
  nn::add_inplace(mc, y1, y2);
  SEPPIA_TEST_EQ(y1.rows, 8);
  SEPPIA_TEST_EQ(y1.cols, 64);
  SEPPIA_TEST_EQ(y2.rows, 8);
  SEPPIA_TEST_EQ(y2.cols, 64);
  SEPPIA_TEST_EQ(mc.total_bytes(), std::size_t{2048});

  const nn::Tensor<__nv_bfloat16> bad{nullptr, 7, 64};
  SEPPIA_TEST_THROWS((nn::RmsNorm<__nv_bfloat16>{}.forward(mc, x, bad)), std::invalid_argument);
  SEPPIA_TEST_THROWS((nn::LayerNorm<__nv_bfloat16>{}.forward(mc, x, bad)), std::invalid_argument);
  SEPPIA_TEST_THROWS(nn::add_inplace(mc, bad, x), std::invalid_argument);
}

}

int main() {
  return seppia::test::run("nn_ctx", [] {
    test_tensor_views_and_slices();
    test_coded_tensor();
    test_ctx_measure_and_scope_peak();
    test_ctx_over_pointers_and_lifo();
    test_tap_and_measuring_ops();
  });
}
