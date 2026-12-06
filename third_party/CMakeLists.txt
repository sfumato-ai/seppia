# Repository-pinned third-party libraries for seppia. No configure-time downloads, no system packages.

# nlohmann json (header only): #include <nlohmann/json.hpp>
add_library(seppia_nlohmann_json INTERFACE)
target_include_directories(seppia_nlohmann_json SYSTEM INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
add_library(nlohmann_json::nlohmann_json ALIAS seppia_nlohmann_json)

# cpp-httplib (header only): #include <httplib.h>
add_library(seppia_httplib INTERFACE)
target_include_directories(seppia_httplib SYSTEM INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/cpp-httplib)
target_link_libraries(seppia_httplib INTERFACE Threads::Threads)
if(WIN32)
  target_link_libraries(seppia_httplib INTERFACE ws2_32 crypt32)
endif()
add_library(httplib::httplib ALIAS seppia_httplib)

# utf8proc (compiled, static): #include <utf8proc/utf8proc.h>
add_library(seppia_utf8proc STATIC utf8proc/utf8proc.c)
target_include_directories(seppia_utf8proc SYSTEM PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(seppia_utf8proc PUBLIC UTF8PROC_STATIC)

# spdlog with bundled fmt: spdlog::spdlog
add_subdirectory(spdlog)

# llama.cpp's Jinja runtime: seppia_jinja (#include <jinja/runtime.h>)
add_subdirectory(llama-jinja)

# stb_image (header only, compiled once by src/image/stb_image_impl.cpp): #include <stb/stb_image.h>
add_library(seppia_stb INTERFACE)
target_include_directories(seppia_stb SYSTEM INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})

# libwebp 1.6.0, decoder only (compiled, static): generic C + x86 SIMD (HAVE_CONFIG_H prevents
# ARM64 builds from requiring unvendored *_neon.c sources). #include <webp/decode.h>, <webp/demux.h>
add_library(seppia_webp STATIC
  libwebp/src/dec/alpha_dec.c
  libwebp/src/dec/buffer_dec.c
  libwebp/src/dec/frame_dec.c
  libwebp/src/dec/idec_dec.c
  libwebp/src/dec/io_dec.c
  libwebp/src/dec/quant_dec.c
  libwebp/src/dec/tree_dec.c
  libwebp/src/dec/vp8_dec.c
  libwebp/src/dec/vp8l_dec.c
  libwebp/src/dec/webp_dec.c
  libwebp/src/demux/anim_decode.c
  libwebp/src/demux/demux.c
  libwebp/src/dsp/alpha_processing.c
  libwebp/src/dsp/alpha_processing_sse2.c
  libwebp/src/dsp/alpha_processing_sse41.c
  libwebp/src/dsp/cpu.c
  libwebp/src/dsp/dec.c
  libwebp/src/dsp/dec_clip_tables.c
  libwebp/src/dsp/dec_sse2.c
  libwebp/src/dsp/dec_sse41.c
  libwebp/src/dsp/filters.c
  libwebp/src/dsp/filters_sse2.c
  libwebp/src/dsp/lossless_avx2.c
  libwebp/src/dsp/lossless.c
  libwebp/src/dsp/lossless_sse2.c
  libwebp/src/dsp/lossless_sse41.c
  libwebp/src/dsp/rescaler.c
  libwebp/src/dsp/rescaler_sse2.c
  libwebp/src/dsp/upsampling.c
  libwebp/src/dsp/upsampling_sse2.c
  libwebp/src/dsp/upsampling_sse41.c
  libwebp/src/dsp/yuv.c
  libwebp/src/dsp/yuv_sse2.c
  libwebp/src/dsp/yuv_sse41.c
  libwebp/src/utils/bit_reader_utils.c
  libwebp/src/utils/color_cache_utils.c
  libwebp/src/utils/filters_utils.c
  libwebp/src/utils/huffman_utils.c
  libwebp/src/utils/palette.c
  libwebp/src/utils/quant_levels_dec_utils.c
  libwebp/src/utils/random_utils.c
  libwebp/src/utils/rescaler_utils.c
  libwebp/src/utils/thread_utils.c
  libwebp/src/utils/utils.c
)
target_compile_definitions(seppia_webp PRIVATE HAVE_CONFIG_H)
target_include_directories(seppia_webp PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/libwebp)
target_include_directories(seppia_webp SYSTEM PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/libwebp/src)
if(MSVC)
  target_compile_options(seppia_webp PRIVATE /w)
else()
  target_compile_options(seppia_webp PRIVATE -w)
endif()
set_target_properties(seppia_webp PROPERTIES C_VISIBILITY_PRESET hidden)

# mlc-ai/xgrammar v0.2.9 (Apache-2.0): structured-output grammar engine (#include <xgrammar/xgrammar.h>)
add_library(seppia_xgrammar STATIC
  xgrammar/cpp/compiled_grammar.cc
  xgrammar/cpp/config.cc
  xgrammar/cpp/converter_ext/cohere.cc
  xgrammar/cpp/converter_ext/deepseek.cc
  xgrammar/cpp/converter_ext/gemma.cc
  xgrammar/cpp/converter_ext/glm.cc
  xgrammar/cpp/converter_ext/kimi_k3.cc
  xgrammar/cpp/converter_ext/minimax.cc
  xgrammar/cpp/converter_ext/minimax_m3.cc
  xgrammar/cpp/converter_ext/qwen.cc
  xgrammar/cpp/earley_parser.cc
  xgrammar/cpp/fsm_builder.cc
  xgrammar/cpp/fsm.cc
  xgrammar/cpp/grammar_builder.cc
  xgrammar/cpp/grammar.cc
  xgrammar/cpp/grammar_compiler.cc
  xgrammar/cpp/grammar_functor.cc
  xgrammar/cpp/grammar_matcher.cc
  xgrammar/cpp/grammar_parser.cc
  xgrammar/cpp/grammar_printer.cc
  xgrammar/cpp/json_schema_converter.cc
  xgrammar/cpp/lark_converter.cc
  xgrammar/cpp/regex_converter.cc
  xgrammar/cpp/structural_tag.cc
  xgrammar/cpp/suffix_automata.cc
  xgrammar/cpp/support/logging.cc
  xgrammar/cpp/support/recursion_guard.cc
  xgrammar/cpp/testing.cc
  xgrammar/cpp/tokenizer_info.cc
)
target_compile_definitions(seppia_xgrammar PRIVATE
  XGRAMMAR_ENABLE_CPPTRACE=0
  XGRAMMAR_ENABLE_INTERNAL_CHECK=0
)
target_include_directories(seppia_xgrammar SYSTEM PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/xgrammar/include
  ${CMAKE_CURRENT_SOURCE_DIR}/xgrammar/3rdparty/picojson
  ${CMAKE_CURRENT_SOURCE_DIR}/xgrammar/3rdparty/dlpack/include
)
target_include_directories(seppia_xgrammar PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/xgrammar/cpp
)
target_link_libraries(seppia_xgrammar PUBLIC Threads::Threads)
if(MSVC)
  target_compile_options(seppia_xgrammar PRIVATE /w)
else()
  target_compile_options(seppia_xgrammar PRIVATE -w)
endif()
set_target_properties(seppia_xgrammar PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden
)
