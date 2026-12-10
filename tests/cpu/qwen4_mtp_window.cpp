#include "models/qwen4/mtp_window.h"
#include "test_support.h"

#include <array>
#include <cstdint>
#include <span>

int main() {
    return seppia::test::run("qwen4_mtp_window", [] {
        using seppia::models::qwen4::MtpWindow;

        MtpWindow w{32768, 0};

        SEPPIA_TEST_EQ(w.reanchor_for_prompt(0, 2048), 0);
        SEPPIA_TEST_EQ(w.pos_base, 0);
        SEPPIA_TEST_EQ(w.cell_of(0), 0);
        SEPPIA_TEST_EQ(w.cell_of(2047), 2047);
        SEPPIA_TEST_CHECK(w.contains(32767));
        SEPPIA_TEST_CHECK(!w.contains(32768));

        SEPPIA_TEST_EQ(w.reanchor_for_prompt(32768, 2048), 0);
        SEPPIA_TEST_EQ(w.pos_base, 32768);
        SEPPIA_TEST_CHECK(!w.contains(32767));
        SEPPIA_TEST_EQ(w.cell_of(32768), 0);
        SEPPIA_TEST_EQ(w.cell_of(34815), 2047);

        SEPPIA_TEST_EQ(w.reanchor_for_prompt(119100, 24), 0);
        SEPPIA_TEST_EQ(w.pos_base, 119100);
        const auto meta = w.encode_meta(119123);
        SEPPIA_TEST_EQ(meta[0], 119123);
        SEPPIA_TEST_EQ(meta[1], 119100);

        MtpWindow restored{32768, 0};
        SEPPIA_TEST_CHECK(restored.can_adopt_meta(meta));
        int pos = -1;
        int base = 0;
        SEPPIA_TEST_CHECK(restored.decode_meta(meta, pos, base));
        SEPPIA_TEST_EQ(pos, 119123);
        SEPPIA_TEST_EQ(base, 119100);
        restored.pos_base = base;
        SEPPIA_TEST_EQ(restored.cell_of(119123), 23);
        SEPPIA_TEST_EQ(restored.reanchor_for_prompt(119124, 24), 0);
        SEPPIA_TEST_EQ(restored.pos_base, 119100);

        const std::array<int32_t, 1> legacy_ok{5000};
        SEPPIA_TEST_CHECK(restored.can_adopt_meta(legacy_ok));
        SEPPIA_TEST_CHECK(restored.decode_meta(legacy_ok, pos, base));
        SEPPIA_TEST_EQ(pos, 5000);
        SEPPIA_TEST_EQ(base, 0);

        const std::array<int32_t, 1> legacy_oob{623974};
        SEPPIA_TEST_CHECK(!restored.can_adopt_meta(legacy_oob));

        const std::array<int32_t, 2> bad_span{119123, 50000};
        SEPPIA_TEST_CHECK(!restored.can_adopt_meta(bad_span));

        const std::array<int32_t, 2> bad_neg_base{100, -1};
        SEPPIA_TEST_CHECK(!restored.can_adopt_meta(bad_neg_base));

        const std::array<int32_t, 2> empty_ok{-1, 0};
        SEPPIA_TEST_CHECK(restored.can_adopt_meta(empty_ok));
        const std::array<int32_t, 2> empty_bad{-1, 100};
        SEPPIA_TEST_CHECK(!restored.can_adopt_meta(empty_bad));

        MtpWindow tiny{64, 0};
        const int skip = tiny.reanchor_for_prompt(1000, 200);
        SEPPIA_TEST_EQ(skip, 168);
        SEPPIA_TEST_EQ(tiny.pos_base, 1168);
        SEPPIA_TEST_CHECK(tiny.contains(1199));
        SEPPIA_TEST_EQ(tiny.cell_of(1199), 31);
        SEPPIA_TEST_EQ(tiny.remaining_from(1199), 33);

        tiny.reanchor_at(200000);
        SEPPIA_TEST_EQ(tiny.pos_base, 200000);
        SEPPIA_TEST_EQ(tiny.cell_of(200000), 0);
        SEPPIA_TEST_EQ(tiny.remaining_from(200000), 64);
    });
}
