#include "cli/hud.h"
#include "seppia/draft.h"
#include "test_support.h"

#include <string>

namespace {

using namespace seppia;

cli::HudState make_state() {
    cli::HudState st;
    st.stats.model_id = "qwen4-35b-a3b";
    st.stats.gpu_name = "NVIDIA GeForce RTX 4090";
    st.stats.vram_used_bytes = std::size_t{20} << 30;
    st.stats.vram_total_bytes = std::size_t{24} << 30;
    st.stats.used_ctx_tokens = 12480;
    st.stats.max_ctx_tokens = 196608;
    st.stats.precision_name = "int8+bf16";
    st.stats.drafter = draft::Kind::dflash2;
    st.stats.ready_s = 12.4;
    st.tel.gpu.util_pct = 62;
    st.tel.gpu.power_w = 287.0;
    st.tel.gpu.power_limit_w = 450.0;
    st.tel.gpu.temp_c = 64;
    st.tel.system.ram_used_bytes = std::size_t{28} << 30;
    st.tel.system.ram_total_bytes = std::size_t{64} << 30;
    st.tel.system.cpu_pct = 14.0;
    st.url = "http://0.0.0.0:8080";
    st.key_mode = "required";
    return st;
}

void test_layout_and_fields() {
    cli::HudState st = make_state();
    st.recent.push_back({"id-1", "10:42:07.100", 84210, 83960, 250, 360, 0.31, 412.3, 0.16, 2.85, "stop"});
    st.total = 1;
    st.median_tok_s = 412.3;

    const std::string plain = cli::format_hud(st, false, 4);

    SEPPIA_TEST_CHECK(plain.find("qwen4-35b-a3b") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("RTX 4090") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("http://0.0.0.0:8080") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("20.0 / 24.0") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("util  62%") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("287/450") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("12480 / 196608") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("dflash2") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("key required") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("412.3") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("250") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("idle") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("stop") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("1 requests") != std::string::npos);

    SEPPIA_TEST_CHECK(plain.find("\x1b[") == std::string::npos);
    SEPPIA_TEST_CHECK(cli::format_hud(st, true, 4).find("\x1b[") != std::string::npos);
}

void test_row_count_is_stable() {
    cli::HudState st = make_state();
    const auto count_lines = [](const std::string& s) {
        std::size_t n = 0;
        for (const char c : s) n += (c == '\n');
        return n;
    };

    const std::size_t empty_lines = count_lines(cli::format_hud(st, false, 6));
    for (int i = 0; i < 20; ++i) {
        st.recent.push_back({"id-n", "10:42:07.100", 1498, 1400, 98, 360, 0.3, 400.0, 0.16, 2.5, "stop"});
    }
    SEPPIA_TEST_EQ(count_lines(cli::format_hud(st, false, 6)), empty_lines);
    SEPPIA_TEST_EQ(count_lines(cli::format_hud(st, false, 12)), empty_lines + 6);
}

void test_truncation_is_surfaced() {
    cli::HudState st = make_state();
    st.total = 66;
    st.truncated = 3;
    st.median_tok_s = 398.0;
    const std::string plain = cli::format_hud(st, false, 2);
    SEPPIA_TEST_CHECK(plain.find("66 requests") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("truncated 3 (5%)") != std::string::npos);

    const std::string colored = cli::format_hud(st, true, 2);
    st.truncated = 0;
    SEPPIA_TEST_CHECK(colored != cli::format_hud(st, true, 2));
}

void test_in_flight_replaces_idle() {
    cli::HudState st = make_state();
    SEPPIA_TEST_CHECK(cli::format_hud(st, false, 2).find("idle") != std::string::npos);

    st.in_flight.active = true;
    st.in_flight.prompt_tokens = 84210;
    st.in_flight.elapsed_s = 3.5;
    const std::string busy = cli::format_hud(st, false, 2);
    SEPPIA_TEST_CHECK(busy.find("idle") == std::string::npos);
    SEPPIA_TEST_CHECK(busy.find("running") != std::string::npos);
    SEPPIA_TEST_CHECK(busy.find("reading") != std::string::npos);
    SEPPIA_TEST_CHECK(busy.find("84,210") != std::string::npos);
    SEPPIA_TEST_CHECK(busy.find("3.5 s") != std::string::npos);

    cli::HudState est = st;
    est.in_flight.rate_tok_s = 10000.0;
    est.in_flight.elapsed_s = 4.2;
    const std::string with_bar = cli::format_hud(est, false, 2);
    SEPPIA_TEST_CHECK(with_bar.find("est") != std::string::npos);
    SEPPIA_TEST_CHECK(with_bar.find("#") != std::string::npos);

    est.in_flight.elapsed_s = 9999.0;
    SEPPIA_TEST_CHECK(cli::format_hud(est, false, 2).find("100%") == std::string::npos);

    st.in_flight.prefilled = true;
    st.in_flight.reused_tokens = 84000;
    st.in_flight.generated_tokens = 128;
    st.in_flight.prefill_s = 1.5;
    const std::string writing = cli::format_hud(st, false, 2);
    SEPPIA_TEST_CHECK(writing.find("reading") == std::string::npos);
    SEPPIA_TEST_CHECK(writing.find("cache hit 84,000 of 84,210") != std::string::npos);
    SEPPIA_TEST_CHECK(writing.find("writing 128 tok") != std::string::npos);
    SEPPIA_TEST_CHECK(writing.find("64 tok/s") != std::string::npos);
}

void test_messages_are_shown_and_tinted() {
    cli::HudState st = make_state();
    st.messages.push_back({"10:42:01.000", "info", "listening on 0.0.0.0:8080"});
    st.messages.push_back({"10:42:09.500", "error", "this server does not take images"});

    const std::string plain = cli::format_hud(st, false, 2);
    SEPPIA_TEST_CHECK(plain.find("listening on 0.0.0.0:8080") != std::string::npos);
    SEPPIA_TEST_CHECK(plain.find("does not take images") != std::string::npos);

    cli::HudState quiet = make_state();
    SEPPIA_TEST_CHECK(cli::format_hud(st, true, 2) != cli::format_hud(quiet, true, 2));

    const auto count_lines = [](const std::string& text) {
        std::size_t n = 0;
        for (const char c : text) n += (c == '\n');
        return n;
    };
    SEPPIA_TEST_EQ(count_lines(cli::format_hud(st, false, 3)),
                   count_lines(cli::format_hud(quiet, false, 3)));

    cli::HudState many = make_state();
    for (int i = 0; i < 12; ++i) many.messages.push_back({"10:42:01.000", "warn", "noise"});
    SEPPIA_TEST_EQ(count_lines(cli::format_hud(many, false, 3)),
                   count_lines(cli::format_hud(quiet, false, 3)));
}

void test_missing_telemetry_is_not_fatal() {
    cli::HudState st;
    st.url = "http://127.0.0.1:8080";
    const std::string plain = cli::format_hud(st, false, 3);
    SEPPIA_TEST_CHECK(!plain.empty());
    SEPPIA_TEST_CHECK(plain.find("0 requests") != std::string::npos);
}

}  // namespace

void test_events_arrive_out_of_order() {
    cli::HudTracker t;
    t.feed("start", "id=abc prompt=105466");
    SEPPIA_TEST_CHECK(t.state().in_flight.active);
    SEPPIA_TEST_EQ(t.state().in_flight.prompt_tokens, 105466);

    t.feed("prefilled", "id=abc reused=0");
    SEPPIA_TEST_CHECK(t.state().in_flight.prefilled);
    t.feed("decode", "id=abc generated=128");
    SEPPIA_TEST_EQ(t.state().in_flight.generated_tokens, 128);

    t.feed("chat",
           "id=abc prompt=105466 completion=675 finish=tool_calls ttft_s=10.800 tok_s=305.6");
    SEPPIA_TEST_EQ(t.state().recent.size(), std::size_t{1});
    SEPPIA_TEST_CHECK(!t.state().in_flight.active);
    SEPPIA_TEST_EQ(t.state().recent[0].prefilled_tokens, 0);

    t.feed("request", "id=abc reuse=none reused=0 prefilled=105466 prefill_s=10.800");
    SEPPIA_TEST_EQ(t.state().recent[0].prefilled_tokens, 105466);
    SEPPIA_TEST_EQ(t.state().total, std::size_t{1});

    t.feed("start", "id=xyz prompt=2000");
    t.feed("request", "id=xyz reuse=extend reused=1900 prefilled=100 prefill_s=0.020");
    t.feed("chat", "id=xyz prompt=2000 completion=40 finish=stop ttft_s=0.05 tok_s=300.0");
    SEPPIA_TEST_EQ(t.state().recent[1].prefilled_tokens, 100);
    SEPPIA_TEST_EQ(t.state().recent[1].reused_tokens, 1900);

    SEPPIA_TEST_CHECK(t.state().in_flight.rate_tok_s > 0.0);

    t.feed("cancel", "id=xyz");
    SEPPIA_TEST_EQ(t.state().cancelled, std::size_t{1});
}

int main() {
    return seppia::test::run("cli_hud", [] {
        test_layout_and_fields();
        test_row_count_is_stable();
        test_truncation_is_surfaced();
        test_in_flight_replaces_idle();
        test_messages_are_shown_and_tinted();
        test_events_arrive_out_of_order();
        test_missing_telemetry_is_not_fatal();
    });
}
