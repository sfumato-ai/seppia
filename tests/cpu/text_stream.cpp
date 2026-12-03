#include "text/chat.h"
#include "text/tokenizer.h"
#include "text/unicode.h"
#include "test_support.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace seppia::text;
using Json = nlohmann::json;

constexpr std::string_view k_split_pattern =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    "|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

ChatFormat make_test_format() {
  Json vocab = Json::object();
  std::int32_t next_cp = 256;
  for (int b = 0; b < 256; ++b) {
    const bool visible = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    vocab[unicode::codepoint_to_utf8(visible ? b : next_cp++)] = b;
  }

  Json added = Json::array();
  std::int32_t next_id = 256;
  const auto add = [&](std::string_view content) {
    added.push_back({{"id", next_id++},
                     {"content", std::string(content)},
                     {"single_word", false},
                     {"lstrip", false},
                     {"rstrip", false},
                     {"normalized", false},
                     {"special", true}});
  };
  add(k_endoftext);
  add(k_message_user);
  add(k_message_model);
  add(k_message_system);
  add(k_message_tool);
  add(k_content_text);
  add(k_content_image);
  add(k_end_sampling);
  add(k_content_thinking);
  add(k_end_message);
  add(k_content_tool_error);
  add(k_content_invoke_tool_json);
  add(k_content_invoke_tool_text);

  Json root = {
      {"normalizer", nullptr},
      {"pre_tokenizer",
       {{"type", "Sequence"},
        {"pretokenizers",
         Json::array({{{"type", "Split"},
                       {"pattern", {{"Regex", std::string(k_split_pattern)}}},
                       {"behavior", "Isolated"},
                       {"invert", false}},
                      {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}}})}}},
      {"decoder", {{"type", "ByteLevel"}}},
      {"added_tokens", added},
      {"model",
       {{"type", "BPE"},
        {"ignore_merges", true},
        {"byte_fallback", false},
        {"dropout", nullptr},
        {"vocab", vocab},
        {"merges", Json::array()}}},
  };
  return ChatFormat::from_parts(Tokenizer::from_json(root.dump()), "{{ messages[0].content }}");
}

std::vector<int32_t> raw_bytes_to_ids(std::string_view bytes) {
  std::vector<int32_t> ids;
  ids.reserve(bytes.size());
  for (const char c : bytes) ids.push_back(static_cast<unsigned char>(c));
  return ids;
}

void append_ids(std::vector<int32_t>& dst, const std::vector<int32_t>& src) {
  dst.insert(dst.end(), src.begin(), src.end());
}

void test_thinking_and_text(const ChatFormat& fmt) {
  const std::string seq =
      "<|message_model|><|content_thinking|>2+2=4<|end_message|>"
      "<|message_model|><|content_text|>The answer is 4.<|end_message|>"
      "<|content_model_end_sampling|>";
  const auto ids = fmt.tokenizer().encode(seq, true);
  StreamParser p = fmt.parser({});
  std::vector<Delta> all;
  for (const int32_t id : ids) p.feed(id, all);
  SEPPIA_TEST_CHECK(p.finished());
  p.finish(all);
  const Completion r = p.result();
  SEPPIA_TEST_EQ(r.reasoning_content, "2+2=4");
  SEPPIA_TEST_EQ(r.content, "The answer is 4.");
  SEPPIA_TEST_CHECK(r.tool_calls.empty());
  SEPPIA_TEST_CHECK(r.finish_reason.has_value());
  SEPPIA_TEST_EQ(*r.finish_reason, "stop");

  const auto merged = merge_deltas(all);
  SEPPIA_TEST_EQ(merged.size(), std::size_t{2});
  SEPPIA_TEST_EQ(merged[0].reasoning_content, "2+2=4");
  SEPPIA_TEST_EQ(merged[1].content, "The answer is 4.");

  const Completion np = fmt.parse(ids);
  SEPPIA_TEST_EQ(np.reasoning_content, r.reasoning_content);
  SEPPIA_TEST_EQ(np.content, r.content);
  SEPPIA_TEST_CHECK(np.finish_reason == r.finish_reason);
}

void test_split_utf8_and_invalid(const ChatFormat& fmt) {
  const auto id_of = [&](std::string_view s) { return *fmt.tokenizer().token_id(s); };
  const std::string emoji_text = "é中😀👍🏽 ok";
  std::vector<int32_t> ids = {id_of(k_message_model), id_of(k_content_text)};
  append_ids(ids, raw_bytes_to_ids(emoji_text));
  ids.push_back(id_of(k_end_message));
  ids.push_back(id_of(k_end_sampling));

  StreamParser p = fmt.parser({});
  std::vector<Delta> deltas;
  for (const int32_t id : ids) {
    const auto step = p.feed(id);
    for (const auto& d : step) {
      SEPPIA_TEST_CHECK(unicode::is_valid_utf8(d.content));
      deltas.push_back(d);
    }
    SEPPIA_TEST_CHECK(p.pending_utf8_bytes() <= 4);
  }
  p.finish(deltas);
  SEPPIA_TEST_EQ(p.result().content, emoji_text);
  SEPPIA_TEST_EQ(p.pending_utf8_bytes(), std::size_t{0});

  {
    std::vector<int32_t> cut = {id_of(k_message_model), id_of(k_content_text), 'o', 'k', 0xF0, 0x9F};
    StreamParser pc = fmt.parser({});
    for (const int32_t id : cut) (void)pc.feed(id);
    SEPPIA_TEST_EQ(pc.result().content, "ok");
    const auto fin = pc.finish();
    SEPPIA_TEST_EQ(fin.size(), std::size_t{1});
    SEPPIA_TEST_EQ(fin[0].content, "\xEF\xBF\xBD");
    SEPPIA_TEST_EQ(pc.result().content, "ok\xEF\xBF\xBD");
    SEPPIA_TEST_EQ(*pc.finish_reason(), "length");
  }

  {
    std::vector<int32_t> bad = {id_of(k_message_model), id_of(k_content_text), 'a', 0x80, 'b',
                                id_of(k_end_message),   id_of(k_end_sampling)};
    StreamParser pb = fmt.parser({});
    std::vector<Delta> d0 = pb.feed(bad[0]);
    std::vector<Delta> d1 = pb.feed(bad[1]);
    std::vector<Delta> d2 = pb.feed(bad[2]);
    std::vector<Delta> d3 = pb.feed(bad[3]);
    std::vector<Delta> d4 = pb.feed(bad[4]);
    SEPPIA_TEST_CHECK(d0.empty() && d1.empty());
    SEPPIA_TEST_EQ(d2.size(), std::size_t{1});
    SEPPIA_TEST_EQ(d2[0].content, "a");
    SEPPIA_TEST_CHECK(d3.empty());
    SEPPIA_TEST_EQ(d4.size(), std::size_t{1});
    SEPPIA_TEST_EQ(d4[0].content, "\xEF\xBF\xBD" "b");
    (void)pb.feed(bad[5]);
    (void)pb.feed(bad[6]);
    (void)pb.finish();
    SEPPIA_TEST_EQ(pb.result().content, "a\xEF\xBF\xBD" "b");
  }
}

void test_think_tags(const ChatFormat& fmt) {
  const auto id_of = [&](std::string_view s) { return *fmt.tokenizer().token_id(s); };
  const std::string body = "<think>step 1 <tag> step 2</think>Final answer <thi";
  std::vector<int32_t> ids = {id_of(k_message_model), id_of(k_content_text)};
  append_ids(ids, raw_bytes_to_ids(body));
  ids.push_back(id_of(k_end_message));
  ids.push_back(id_of(k_end_sampling));

  StreamOptions opts;
  opts.parse_think_tags = true;
  StreamParser p = fmt.parser({}, opts);
  std::vector<Delta> deltas;
  for (const int32_t id : ids) {
    p.feed(id, deltas);
    SEPPIA_TEST_CHECK(p.pending_tag_bytes() <= 7);
  }
  p.finish(deltas);
  const Completion r = p.result();
  SEPPIA_TEST_EQ(r.reasoning_content, "step 1 <tag> step 2");
  SEPPIA_TEST_EQ(r.content, "Final answer <thi");
  SEPPIA_TEST_EQ(p.pending_tag_bytes(), std::size_t{0});

  StreamOptions stop_opts;
  stop_opts.parse_think_tags = true;
  stop_opts.stop = {"STOP"};
  StreamParser ps = fmt.parser({}, stop_opts);
  std::vector<int32_t> sids = {id_of(k_message_model), id_of(k_content_text)};
  append_ids(sids, raw_bytes_to_ids("Hello <think>plan</think>world"));
  sids.push_back(id_of(k_end_message));
  sids.push_back(id_of(k_end_sampling));
  std::vector<Delta> sdeltas;
  for (const int32_t id : sids) ps.feed(id, sdeltas);
  ps.finish(sdeltas);
  std::string before_reason;
  bool seen_reason = false;
  for (const auto& d : sdeltas) {
    if (!d.reasoning_content.empty()) seen_reason = true;
    if (!seen_reason) before_reason += d.content;
  }
  SEPPIA_TEST_EQ(before_reason, "Hello ");
  SEPPIA_TEST_EQ(ps.result().reasoning_content, "plan");
  SEPPIA_TEST_EQ(ps.result().content, "Hello world");
}

void test_tool_calls(const ChatFormat& fmt) {
  const auto id_of = [&](std::string_view s) { return *fmt.tokenizer().token_id(s); };
  int counter = 0;
  auto factory = [&counter] { return "call_" + std::to_string(counter++); };

  {
    std::vector<int32_t> ids = {id_of(k_message_model)};
    append_ids(ids, raw_bytes_to_ids("get_weather"));
    ids.push_back(id_of(k_content_invoke_tool_json));
    append_ids(ids, raw_bytes_to_ids(R"({"name":"get_weather","args":{"city":"Paris","nested":{"a":1}}}   )"));
    ids.push_back(id_of(k_end_message));
    ids.push_back(id_of(k_end_sampling));

    StreamParser p = fmt.parser({}, {}, factory);
    std::vector<Delta> deltas;
    for (const int32_t id : ids) p.feed(id, deltas);
    p.finish(deltas);
    const Completion r = p.result();
    SEPPIA_TEST_EQ(r.tool_calls.size(), std::size_t{1});
    SEPPIA_TEST_EQ(r.tool_calls[0].id, "call_0");
    SEPPIA_TEST_EQ(r.tool_calls[0].name, "get_weather");
    SEPPIA_TEST_EQ(r.tool_calls[0].arguments, R"({"city":"Paris","nested":{"a":1}})");
    SEPPIA_TEST_EQ(*r.finish_reason, "tool_calls");

    const auto merged = merge_deltas(deltas);
    SEPPIA_TEST_EQ(merged.size(), std::size_t{1});
    SEPPIA_TEST_CHECK(merged[0].tool_call.has_value());
    SEPPIA_TEST_EQ(merged[0].tool_call->arguments, R"({"city":"Paris","nested":{"a":1}})");
  }

  {
    counter = 0;
    std::vector<int32_t> ids = {id_of(k_message_model)};
    append_ids(ids, raw_bytes_to_ids("fallback_fn"));
    ids.push_back(id_of(k_content_invoke_tool_json));
    append_ids(ids, raw_bytes_to_ids(R"({"args":{"x":2},"name":""})"));
    ids.push_back(id_of(k_end_message));
    ids.push_back(id_of(k_end_sampling));

    const Completion r = fmt.parse(ids, {}, {}, factory);
    SEPPIA_TEST_EQ(r.tool_calls.size(), std::size_t{1});
    SEPPIA_TEST_EQ(r.tool_calls[0].name, "fallback_fn");
    SEPPIA_TEST_EQ(r.tool_calls[0].arguments, R"({"x":2})");
    SEPPIA_TEST_EQ(*r.finish_reason, "tool_calls");
  }

  {
    counter = 0;
    StreamOptions opts;
    opts.accumulate = false;
    opts.id_factory = factory;
    std::vector<int32_t> ids = {id_of(k_message_model)};
    append_ids(ids, raw_bytes_to_ids("f"));
    ids.push_back(id_of(k_content_invoke_tool_json));
    append_ids(ids, raw_bytes_to_ids(R"({"name":"f","args":{"k":"v"}})"));
    ids.push_back(id_of(k_end_message));
    ids.push_back(id_of(k_end_sampling));

    StreamParser p = fmt.parser({}, opts);
    std::vector<Delta> deltas;
    for (const int32_t id : ids) p.feed(id, deltas);
    p.finish(deltas);
    SEPPIA_TEST_EQ(*p.finish_reason(), "tool_calls");
    SEPPIA_TEST_CHECK(p.result().tool_calls.empty());
    const auto merged = merge_deltas(deltas);
    SEPPIA_TEST_EQ(merged.size(), std::size_t{1});
    SEPPIA_TEST_EQ(merged[0].tool_call->arguments, R"({"k":"v"})");
  }
}

void test_stop_strings(const ChatFormat& fmt) {
  const auto id_of = [&](std::string_view s) { return *fmt.tokenizer().token_id(s); };
  std::vector<int32_t> ids = {id_of(k_message_model), id_of(k_content_text)};
  append_ids(ids, raw_bytes_to_ids("hello 😀 world"));
  ids.push_back(id_of(k_end_message));

  StreamParser p = fmt.parser({}, {"😀"});
  std::vector<Delta> deltas;
  for (const int32_t id : ids) p.feed(id, deltas);
  p.finish(deltas);
  SEPPIA_TEST_CHECK(p.finished());
  SEPPIA_TEST_EQ(p.result().content, "hello ");
  SEPPIA_TEST_EQ(*p.finish_reason(), "stop");
}

void test_long_stream_stability(const ChatFormat& fmt) {
  const auto id_of = [&](std::string_view s) { return *fmt.tokenizer().token_id(s); };
  const auto prefill = fmt.no_thinking_prefill();

  StreamOptions opts;
  opts.stop = {"<END_MARKER>"};
  opts.accumulate = false;
  opts.parse_think_tags = true;
  StreamParser p = fmt.parser(prefill, opts);

  const std::string chunk = "abc😀";
  std::vector<Delta> deltas;
  std::size_t total_bytes = 0;
  constexpr int k_tokens = 100000;
  for (int i = 0; i < k_tokens; ++i) {
    deltas.clear();
    const int32_t tok = static_cast<unsigned char>(chunk[static_cast<std::size_t>(i) % chunk.size()]);
    p.feed(tok, deltas);
    for (const auto& d : deltas) total_bytes += d.content.size() + d.reasoning_content.size();
    SEPPIA_TEST_CHECK(p.pending_utf8_bytes() <= 64);
    SEPPIA_TEST_CHECK(p.held_stop_bytes() <= 64);
    SEPPIA_TEST_CHECK(p.pending_tag_bytes() <= 7);
  }
  deltas.clear();
  p.finish(deltas);
  for (const auto& d : deltas) total_bytes += d.content.size() + d.reasoning_content.size();
  SEPPIA_TEST_EQ(p.num_tokens(), k_tokens);
  SEPPIA_TEST_CHECK(total_bytes > 90000);
  SEPPIA_TEST_CHECK(p.result().content.empty());

  StreamOptions adv_opts;
  adv_opts.accumulate = false;
  StreamParser adv = fmt.parser(prefill, adv_opts);
  for (int i = 0; i < 10000; ++i) {
    deltas.clear();
    adv.feed(0xFF, deltas);
    SEPPIA_TEST_CHECK(adv.pending_utf8_bytes() <= 64);
  }
  deltas.clear();
  adv.finish(deltas);
  SEPPIA_TEST_EQ(adv.pending_utf8_bytes(), std::size_t{0});

  StreamOptions tool_opts;
  tool_opts.accumulate = false;
  tool_opts.id_factory = [] { return std::string("call_long"); };
  StreamParser tp = fmt.parser({}, tool_opts);
  tp.feed(id_of(k_message_model), deltas);
  tp.feed(id_of(k_content_invoke_tool_json), deltas);
  for (const int32_t id : raw_bytes_to_ids(R"({"name":"write","args":{"data":")")) {
    deltas.clear();
    tp.feed(id, deltas);
  }
  std::size_t arg_bytes = 0;
  for (int i = 0; i < 50000; ++i) {
    deltas.clear();
    tp.feed('x', deltas);
    for (const auto& d : deltas) {
      if (d.tool_call) arg_bytes += d.tool_call->arguments.size();
    }
  }
  for (const int32_t id : raw_bytes_to_ids(R"("}})")) {
    deltas.clear();
    tp.feed(id, deltas);
    for (const auto& d : deltas) {
      if (d.tool_call) arg_bytes += d.tool_call->arguments.size();
    }
  }
  deltas.clear();
  tp.feed(id_of(k_end_message), deltas);
  tp.feed(id_of(k_end_sampling), deltas);
  tp.finish(deltas);
  SEPPIA_TEST_EQ(*tp.finish_reason(), "tool_calls");
  SEPPIA_TEST_CHECK(arg_bytes >= 50000);
}

}  // namespace

int main() {
  return seppia::test::run("text_stream", [] {
    const ChatFormat fmt = make_test_format();
    test_thinking_and_text(fmt);
    test_split_utf8_and_invalid(fmt);
    test_think_tags(fmt);
    test_tool_calls(fmt);
    test_stop_strings(fmt);
    test_long_stream_stability(fmt);
  });
}
