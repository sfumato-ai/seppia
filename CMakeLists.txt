cmake_minimum_required(VERSION 3.28)

project(seppia VERSION 0.8.6 LANGUAGES C CXX)

option(SEPPIA_ENABLE_CUDA "Build CUDA backend, kernels, and GPU tests" ON)
option(SEPPIA_BUILD_TESTS "Build Seppia test targets" ON)
option(SEPPIA_BUILD_CLI "Build Seppia CLI binary" ON)
option(SEPPIA_STATIC_CRT "Link Windows standalone CLI with static MSVC CRT (/MT) and static cudart (disables COMPONENT sdk)" OFF)
option(SEPPIA_ENABLE_FAULT_INJECTION "Enable internal test/chaos fault injection hooks" ${SEPPIA_BUILD_TESTS})
option(SEPPIA_BUILD_CUPTI_LEDGER "Build Linux CUPTI kernel launch ledger injection .so" OFF)
option(SEPPIA_WARNINGS_AS_ERRORS "Treat compiler warnings as errors on Seppia targets" OFF)

if(SEPPIA_STATIC_CRT)
  if(NOT SEPPIA_BUILD_CLI)
    message(FATAL_ERROR "SEPPIA_STATIC_CRT=ON is strictly for standalone COMPONENT cli builds (requires SEPPIA_BUILD_CLI=ON)")
  endif()
  if(MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
  endif()
  if(SEPPIA_ENABLE_CUDA)
    set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
  endif()
else()
  if(MSVC)
    if(DEFINED CMAKE_MSVC_RUNTIME_LIBRARY AND NOT CMAKE_MSVC_RUNTIME_LIBRARY MATCHES "DLL")
      message(FATAL_ERROR "SEPPIA_STATIC_CRT=OFF requires dynamic MSVC CRT (MultiThreaded*DLL), got CMAKE_MSVC_RUNTIME_LIBRARY='${CMAKE_MSVC_RUNTIME_LIBRARY}'")
    elseif(NOT DEFINED CMAKE_MSVC_RUNTIME_LIBRARY)
      set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
    endif()
  endif()
  if(SEPPIA_ENABLE_CUDA)
    set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
  endif()
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(SEPPIA_HAS_SM120A_ENABLED OFF)
if(SEPPIA_ENABLE_CUDA)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_EXTENSIONS OFF)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86 89 120)
  endif()
  find_package(CUDAToolkit REQUIRED)

  set(_seppia_120a_archs)
  foreach(_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
    if(_arch MATCHES "^(12[01])(a|f)?(-(real|virtual))?$")
      list(APPEND _seppia_120a_archs ${CMAKE_MATCH_1})
    endif()
  endforeach()
  list(REMOVE_DUPLICATES _seppia_120a_archs)
  if(_seppia_120a_archs AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
    set(SEPPIA_HAS_SM120A_ENABLED ON)
    set(_seppia_120_defs SEPPIA_HAS_SM120A=1)
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.9")
      list(APPEND _seppia_120_defs SEPPIA_HAS_SM120F=1)
    else()
      foreach(_a IN LISTS _seppia_120a_archs)
        list(APPEND _seppia_120_defs SEPPIA_HAS_SM${_a}A_ARCH=1)
      endforeach()
    endif()
  endif()
endif()

if(MSVC)
  add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/utf-8;/Zc:__cplusplus;/bigobj>")
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  if(SEPPIA_STATIC_CRT)
    add_compile_definitions(_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR)
  endif()
endif()

if(MSVC AND NOT DEFINED CMAKE_MSVC_DEBUG_INFORMATION_FORMAT)
  set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT "$<$<CONFIG:Debug,RelWithDebInfo>:Embedded>")
endif()

find_package(Threads REQUIRED)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(CheckCXXCompilerFlag)
add_subdirectory(third_party)

function(seppia_apply_warnings target)
  get_target_property(_type ${target} TYPE)
  if(_type STREQUAL "INTERFACE_LIBRARY")
    return()
  endif()
  if(MSVC)
    set(_msvc_flags /W4 /utf-8 /Zc:preprocessor /Zc:__cplusplus /bigobj /wd4100 /wd4244 /wd4267 /wd4324 /we4715 /we4062)
    if(SEPPIA_WARNINGS_AS_ERRORS)
      list(APPEND _msvc_flags /WX)
    endif()
    target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${_msvc_flags}>")
  else()
    set(_cxx_flags -Wall -Wextra -Wno-missing-field-initializers -Werror=switch -Werror=return-type -Wformat -Wformat-security -Woverloaded-virtual)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
      list(APPEND _cxx_flags -Wno-dangling-reference)
      if(CMAKE_CXX_FLAGS MATCHES "-fsanitize=" OR CMAKE_CXX_FLAGS_RELWITHDEBINFO MATCHES "-fsanitize=")
        list(APPEND _cxx_flags -Wno-maybe-uninitialized)
      endif()
    endif()
    if(SEPPIA_WARNINGS_AS_ERRORS)
      list(APPEND _cxx_flags -Werror)
    endif()
    target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${_cxx_flags}>")
    if(NOT CMAKE_CXX_FLAGS MATCHES "-fsanitize=" AND NOT CMAKE_CXX_FLAGS_RELWITHDEBINFO MATCHES "-fsanitize=")
      if(target MATCHES "^test_")
        set(_frame_limit 65536)
      else()
        set(_frame_limit 32768)
      endif()
      target_compile_options(${target} PRIVATE
        "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CONFIG:Debug>>>:-Wframe-larger-than=${_frame_limit}>"
      )
    endif()
  endif()
  if(SEPPIA_ENABLE_CUDA)
    target_compile_options(${target} PRIVATE
      "$<$<COMPILE_LANGUAGE:CUDA>:--Werror=cross-execution-space-call>"
      "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:RelWithDebInfo>>:-lineinfo>"
      "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:--ptxas-options=--warn-on-local-memory-usage>"
    )
    if(MSVC)
      target_compile_options(${target} PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/Zc:preprocessor,/Zc:__cplusplus,/bigobj,/we4062>"
      )
    else()
      target_compile_options(${target} PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Werror=return-type,-Werror=switch,-Werror=unused-function>"
      )
    endif()
  endif()
endfunction()

function(seppia_link target vis)
  get_target_property(_type ${target} TYPE)
  if(_type STREQUAL "INTERFACE_LIBRARY")
    target_link_libraries(${target} INTERFACE ${ARGN})
  else()
    target_link_libraries(${target} ${vis} ${ARGN})
  endif()
endfunction()

function(seppia_configure_120a_target target)
  set_target_properties(${target} PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.9")
    if((CMAKE_VERSION VERSION_GREATER_EQUAL "3.31.8" AND CMAKE_VERSION VERSION_LESS "4.0") OR
       CMAKE_VERSION VERSION_GREATER_EQUAL "4.0.2")
      set_target_properties(${target} PROPERTIES CUDA_ARCHITECTURES "120f-real")
    else()
      set_target_properties(${target} PROPERTIES CUDA_ARCHITECTURES OFF)
      target_compile_options(${target} PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:-gencode=arch=compute_120f,code=sm_120f>"
      )
    endif()
  elseif(CMAKE_VERSION VERSION_LESS "3.31")
    set_target_properties(${target} PROPERTIES CUDA_ARCHITECTURES OFF)
    foreach(_a IN LISTS _seppia_120a_archs)
      target_compile_options(${target} PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:-gencode=arch=compute_${_a}a,code=sm_${_a}a>"
      )
    endforeach()
  else()
    set(_seppia_120_real_archs)
    foreach(_a IN LISTS _seppia_120a_archs)
      list(APPEND _seppia_120_real_archs "${_a}a-real")
    endforeach()
    set_target_properties(${target} PROPERTIES CUDA_ARCHITECTURES "${_seppia_120_real_archs}")
  endif()
  seppia_apply_warnings(${target})
endfunction()

macro(seppia_static_library name)
  set(_seppia_sources ${ARGN})
  set(_seppia_120a_sources ${_seppia_sources})
  list(FILTER _seppia_sources EXCLUDE REGEX "_120a\\.cu$")
  list(FILTER _seppia_120a_sources INCLUDE REGEX "_120a\\.cu$")

  add_library(${name} STATIC ${_seppia_sources})
  target_include_directories(${name} PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/src>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  )
  seppia_apply_warnings(${name})
  if(_seppia_120a_sources AND SEPPIA_HAS_SM120A_ENABLED)
    add_library(${name}_120a OBJECT ${_seppia_120a_sources})
    target_include_directories(${name}_120a PRIVATE
      ${PROJECT_SOURCE_DIR}/include
      ${PROJECT_SOURCE_DIR}/src
    )
    seppia_configure_120a_target(${name}_120a)
    if(TARGET seppia_core_cuda)
      target_link_libraries(${name}_120a PRIVATE seppia_core_cuda)
    endif()
    target_sources(${name} PRIVATE $<TARGET_OBJECTS:${name}_120a>)
  endif()
endmacro()

macro(seppia_library name dir)
  set(_seppia_patterns "${PROJECT_SOURCE_DIR}/${dir}/*.cpp")
  if(SEPPIA_ENABLE_CUDA)
    list(APPEND _seppia_patterns "${PROJECT_SOURCE_DIR}/${dir}/*.cu")
  endif()
  file(GLOB _seppia_glob_sources CONFIGURE_DEPENDS ${_seppia_patterns})
  if(_seppia_glob_sources)
    seppia_static_library(${name} ${_seppia_glob_sources})
  else()
    add_library(${name} INTERFACE)
    target_include_directories(${name} INTERFACE
      $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
      $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/src>
      $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    )
  endif()
endmacro()

seppia_static_library(seppia_core_host
  src/core/admission.cpp
  src/core/capacity_host.cpp
  src/core/checkpoint.cpp
  src/core/dma_batch_host.cpp
  src/core/fault.cpp
  src/core/gguf.cpp
  src/core/layout.cpp
  src/core/load_plan.cpp
  src/core/log.cpp
  src/core/os/cpu.cpp
  src/core/os/direct_io.cpp
  src/core/os/fs.cpp
  src/core/os/iommu.cpp
  src/core/os/mapped.cpp
  src/core/os/mem.cpp
  src/core/os/net.cpp
  src/core/os/nvml.cpp
  src/core/os/proc.cpp
  src/core/os/term.cpp
  src/core/os/tls.cpp
  src/core/pack_v3.cpp
  src/core/parse.cpp
  src/core/perf.cpp
  src/core/safetensors.cpp
  src/core/url.cpp
)
seppia_link(seppia_core_host PUBLIC Threads::Threads)
target_compile_definitions(seppia_core_host PUBLIC
  SEPPIA_ENABLE_FAULT_INJECTION=$<BOOL:${SEPPIA_ENABLE_FAULT_INJECTION}>
)
seppia_link(seppia_core_host PRIVATE spdlog::spdlog $<BUILD_INTERFACE:nlohmann_json::nlohmann_json>)
if(UNIX AND NOT APPLE)
  seppia_link(seppia_core_host PRIVATE ${CMAKE_DL_LIBS})
endif()
if(WIN32)
  seppia_link(seppia_core_host PRIVATE ws2_32 secur32 crypt32 bcrypt)
endif()
if(SEPPIA_HAS_SM120A_ENABLED)
  target_compile_definitions(seppia_core_host PRIVATE ${_seppia_120_defs})
endif()

seppia_static_library(seppia_edit_host
  src/edit/parse.cpp
)
seppia_link(seppia_edit_host PUBLIC seppia_core_host)

seppia_static_library(seppia_weights
  src/weights/policy.cpp
  src/weights/repack_moe.cpp
)
seppia_link(seppia_weights PUBLIC seppia_core_host)

seppia_static_library(seppia_gpu_host
  src/gpu/fit.cpp
  src/gpu/memory_plan.cpp
  src/gpu/placement.cpp
  src/gpu/profile.cpp
)
seppia_link(seppia_gpu_host PUBLIC seppia_core_host)
seppia_link(seppia_gpu_host PRIVATE $<BUILD_INTERFACE:nlohmann_json::nlohmann_json>)

seppia_static_library(seppia_tier_host
  src/tier/chunked_slab.cpp
  src/tier/disk.cpp
  src/tier/slab.cpp
)
seppia_link(seppia_tier_host PUBLIC seppia_core_host)

seppia_static_library(seppia_text
  src/text/channels.cpp
  src/text/chat.cpp
  src/text/chat_stream.cpp
  src/text/chat_tool.cpp
  src/text/grammar.cpp
  src/text/jinja.cpp
  src/text/pretokenize.cpp
  src/text/pyjson.cpp
  src/text/tokenizer.cpp
  src/text/tool_args.cpp
  src/text/unicode.cpp
)
seppia_link(seppia_text PUBLIC seppia_core_host nlohmann_json::nlohmann_json)
seppia_link(seppia_text PRIVATE seppia_utf8proc seppia_jinja seppia_xgrammar)

seppia_static_library(seppia_lora_host
  src/lora/keys.cpp
  src/lora/stack.cpp
  src/lora/stack_parse.cpp
)
target_link_libraries(seppia_lora_host PUBLIC seppia_core_host)
target_link_libraries(seppia_lora_host PRIVATE nlohmann_json::nlohmann_json)

seppia_static_library(seppia_models_common_host
  src/models/common/dflash2/config.cpp
  src/models/common/elastic_vmm_host.cpp
  src/models/common/exl3_host.cpp
  src/models/common/expert_tier_plan.cpp
  src/models/common/host_table.cpp
  src/models/common/kv_resident_host.cpp
  src/models/common/logprob_math.cpp
  src/models/common/nvfp4_reorder.cpp
  src/models/common/qcache.cpp
  src/models/common/spec/auto_budget.cpp
  src/models/common/spec/policy.cpp
  src/models/common/spec/suffix.cpp
  src/models/common/spill/avx2.cpp
  src/models/common/spill/avx2_vnni.cpp
  src/models/common/spill/avx512.cpp
  src/models/common/spill/host.cpp
  src/models/common/spill/quant_avx2.cpp
  src/models/common/spill/quant_avx512.cpp
  src/models/common/spill/quant_scalar.cpp
  src/models/common/vision/probe.cpp
)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  if(MSVC)
    set(_sep_avx512_flags /arch:AVX512 /D__F16C__=1 /D__AVX512VNNI__=1 /D__AVX512VBMI__=1 /D__AVX512BF16__=1)
    set(_sep_avx2_flags   /arch:AVX2 /D__F16C__=1)
    set(_sep_avx2_vnni_flags /arch:AVX2 /D__F16C__=1)
  else()
    set(_sep_avx512_flags -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mf16c -mfma)
    set(_sep_avx2_flags   -mavx2 -mfma -mf16c -mno-avx512f)
    check_cxx_compiler_flag("-mavxvnni" SEPPIA_HAS_MAVXVNNI)
    if(SEPPIA_HAS_MAVXVNNI)
      set(_sep_avx2_vnni_flags ${_sep_avx2_flags} -mavxvnni)
    else()
      set(_sep_avx2_vnni_flags ${_sep_avx2_flags})
    endif()
  endif()
  set_source_files_properties(src/models/common/spill/avx512.cpp       PROPERTIES COMPILE_OPTIONS "${_sep_avx512_flags}")
  set_source_files_properties(src/models/common/spill/quant_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_sep_avx512_flags}")
  set_source_files_properties(src/models/common/spill/avx2.cpp         PROPERTIES COMPILE_OPTIONS "${_sep_avx2_flags}")
  set_source_files_properties(src/models/common/spill/quant_avx2.cpp   PROPERTIES COMPILE_OPTIONS "${_sep_avx2_flags}")
  set_source_files_properties(src/models/common/spill/avx2_vnni.cpp    PROPERTIES COMPILE_OPTIONS "${_sep_avx2_vnni_flags}")
endif()
target_link_libraries(seppia_models_common_host PUBLIC seppia_core_host seppia_gpu_host seppia_edit_host seppia_lora_host seppia_weights seppia_text)
target_link_libraries(seppia_models_common_host PRIVATE nlohmann_json::nlohmann_json)

seppia_static_library(seppia_model_inkling2_host
  src/models/inkling2/load_host.cpp
  src/models/inkling2/names.cpp
  src/models/inkling2/probe.cpp
  src/models/inkling2/prompt.cpp
)
target_link_libraries(seppia_model_inkling2_host PUBLIC seppia_core_host seppia_gpu_host seppia_weights seppia_text seppia_lora_host)
target_link_libraries(seppia_model_inkling2_host PRIVATE seppia_models_common_host nlohmann_json::nlohmann_json)

seppia_static_library(seppia_model_qwen35_host
  src/models/qwen35/adapters.cpp
  src/models/qwen35/probe.cpp
  src/models/qwen35/prompt.cpp
)
target_link_libraries(seppia_model_qwen35_host PUBLIC seppia_core_host seppia_gpu_host seppia_weights seppia_text)
target_link_libraries(seppia_model_qwen35_host PRIVATE seppia_models_common_host nlohmann_json::nlohmann_json)

seppia_static_library(seppia_model_qwen4_host
  src/models/qwen4/adapters.cpp
  src/models/qwen4/ple.cpp
  src/models/qwen4/probe.cpp
  src/models/qwen4/prompt.cpp
)
target_link_libraries(seppia_model_qwen4_host PUBLIC seppia_core_host seppia_gpu_host seppia_weights seppia_text)
target_link_libraries(seppia_model_qwen4_host PRIVATE seppia_models_common_host nlohmann_json::nlohmann_json)

seppia_static_library(seppia_model_deepseek_host
  src/models/deepseek/engram_host.cpp
  src/models/deepseek/names.cpp
  src/models/deepseek/probe.cpp
  src/models/deepseek/prompt.cpp
)
target_link_libraries(seppia_model_deepseek_host PUBLIC seppia_core_host seppia_text)
target_link_libraries(seppia_model_deepseek_host PRIVATE seppia_models_common_host nlohmann_json::nlohmann_json)

seppia_static_library(seppia_model_nemochonk_host
  src/models/nemochonk/load_host.cpp
  src/models/nemochonk/names.cpp
  src/models/nemochonk/probe.cpp
  src/models/nemochonk/prompt.cpp
)
target_link_libraries(seppia_model_nemochonk_host PUBLIC seppia_core_host seppia_gpu_host seppia_weights seppia_text)
target_link_libraries(seppia_model_nemochonk_host PRIVATE seppia_models_common_host nlohmann_json::nlohmann_json)

seppia_static_library(seppia_model_muse_glimmer_host
  src/models/muse_glimmer/names.cpp
  src/models/muse_glimmer/probe.cpp
  src/models/muse_glimmer/vision_layout.cpp
  src/models/muse_glimmer/prompt.cpp
)
target_link_libraries(seppia_model_muse_glimmer_host PUBLIC seppia_core_host seppia_gpu_host seppia_weights seppia_text)
target_link_libraries(seppia_model_muse_glimmer_host PRIVATE seppia_models_common_host nlohmann_json::nlohmann_json)

set(SEPPIA_RUNTIME_FAMILIES inkling2 qwen4 qwen35 deepseek nemochonk muse_glimmer)
foreach(family IN LISTS SEPPIA_RUNTIME_FAMILIES)
  list(APPEND seppia_family_hosts seppia_model_${family}_host)
  list(APPEND seppia_family_runtimes seppia_model_${family})
  string(APPEND probe_headers "#include \"models/${family}/probe.h\"\n")
  string(APPEND runtime_headers "#include \"models/${family}/${family}.h\"\n")
  string(APPEND probe_entries "${family}::family(),\n")
  string(APPEND runtime_entries "models::${family}::register_family();\n")
  set(_synthetic_cpp "${PROJECT_SOURCE_DIR}/tests/common/synthetic/${family}.cpp")
  if(SEPPIA_BUILD_TESTS AND NOT EXISTS "${_synthetic_cpp}")
    message(FATAL_ERROR "Missing synthetic builder '${_synthetic_cpp}' for runtime family '${family}'")
  endif()
  list(APPEND seppia_synthetic_sources "${_synthetic_cpp}")
  string(APPEND synthetic_headers "#include \"synthetic/${family}.h\"\n")
  string(APPEND synthetic_entries "seppia::test::synthetic::${family}_synthetic(),\n")
endforeach()
foreach(part IN ITEMS probe_headers runtime_headers probe_entries runtime_entries synthetic_headers synthetic_entries)
  file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/generated/${part}.inc" CONTENT "${${part}}")
endforeach()

seppia_static_library(seppia_models_registry_host
  src/models/common/registry.cpp
)
target_include_directories(seppia_models_registry_host PRIVATE "${CMAKE_BINARY_DIR}/generated")
target_link_libraries(seppia_models_registry_host PUBLIC seppia_models_common_host)
target_link_libraries(seppia_models_registry_host PRIVATE
  ${seppia_family_hosts}
  nlohmann_json::nlohmann_json
)

seppia_library(seppia_image src/image)
seppia_link(seppia_image PUBLIC seppia_core_host)
seppia_link(seppia_image PRIVATE seppia_stb seppia_webp)

seppia_static_library(seppia_engine_host
  src/engine/grammar_async.cpp
  src/engine/kv_hash.cpp
  src/engine/kv_pool.cpp
  src/engine/kv_pool_tier.cpp
  src/engine/kv_pool_vmm.cpp
  src/engine/loop.cpp
  src/engine/loop_decode.cpp
  src/engine/loop_tier.cpp
  src/engine/memory_map.cpp
  src/engine/options.cpp
  src/engine/plan.cpp
  src/engine/scheduler.cpp
  src/engine/sources.cpp
)
seppia_link(seppia_engine_host PUBLIC
  seppia_core_host
  seppia_gpu_host
  seppia_tier_host
  seppia_models_common_host
  seppia_models_registry_host
  seppia_weights
)

seppia_static_library(seppia_serve
  src/serve/admin.cpp
  src/serve/anthropic.cpp
  src/serve/reactor.cpp
  src/serve/chat.cpp
  src/serve/completions.cpp
  src/serve/http.cpp
  src/serve/i18n.cpp
  src/serve/media.cpp
  src/serve/metrics.cpp
  src/serve/openai.cpp
  src/serve/openapi.cpp
  src/serve/pipeline.cpp
  src/serve/protocol.cpp
  src/serve/responses.cpp
  src/serve/router.cpp
  src/serve/history.cpp
  src/serve/telemetry.cpp
  src/serve/trace.cpp
)
seppia_link(seppia_serve PUBLIC seppia_engine_host seppia_text seppia_image nlohmann_json::nlohmann_json)

set(SEPPIA_I18N_LOCALES en zh-CN zh-TW ja ko fr de es)
set(WEB_UI_H "${CMAKE_BINARY_DIR}/generated/serve/web_ui.h")
set(ADMIN_UI_H "${CMAKE_BINARY_DIR}/generated/serve/admin_ui.h")
set(WEB_I18N_H "${CMAKE_BINARY_DIR}/generated/serve/web_i18n.h")
set(_seppia_i18n_inputs)
foreach(_loc IN LISTS SEPPIA_I18N_LOCALES)
  list(APPEND _seppia_i18n_inputs "${CMAKE_SOURCE_DIR}/web/i18n/${_loc}.json")
endforeach()
string(JOIN ";" _seppia_i18n_locales_arg ${SEPPIA_I18N_LOCALES})
get_target_property(_seppia_serve_type seppia_serve TYPE)
if(EXISTS "${CMAKE_SOURCE_DIR}/web/index.html" AND NOT _seppia_serve_type STREQUAL "INTERFACE_LIBRARY")
  add_custom_command(
    OUTPUT "${WEB_UI_H}"
    COMMAND ${CMAKE_COMMAND}
      -DINPUT=${CMAKE_SOURCE_DIR}/web/index.html
      -DOUTPUT=${WEB_UI_H}
      -DSYMBOL=k_web_ui_html
      -P ${CMAKE_SOURCE_DIR}/cmake/GenerateWebUI.cmake
    DEPENDS
      "${CMAKE_SOURCE_DIR}/web/index.html"
      "${CMAKE_SOURCE_DIR}/cmake/GenerateWebUI.cmake"
    COMMENT "Generating serve/web_ui.h from web/index.html"
    VERBATIM
  )
  add_custom_command(
    OUTPUT "${ADMIN_UI_H}"
    COMMAND ${CMAKE_COMMAND}
      -DINPUT=${CMAKE_SOURCE_DIR}/web/admin.html
      -DOUTPUT=${ADMIN_UI_H}
      -DSYMBOL=k_admin_ui_html
      -P ${CMAKE_SOURCE_DIR}/cmake/GenerateWebUI.cmake
    DEPENDS
      "${CMAKE_SOURCE_DIR}/web/admin.html"
      "${CMAKE_SOURCE_DIR}/cmake/GenerateWebUI.cmake"
    COMMENT "Generating serve/admin_ui.h from web/admin.html"
    VERBATIM
  )
  add_custom_command(
    OUTPUT "${WEB_I18N_H}"
    COMMAND ${CMAKE_COMMAND}
      "-DI18N_LOCALES=${_seppia_i18n_locales_arg}"
      -DI18N_DIR=${CMAKE_SOURCE_DIR}/web/i18n
      -DOUTPUT=${WEB_I18N_H}
      -P ${CMAKE_SOURCE_DIR}/cmake/GenerateWebUI.cmake
    DEPENDS
      ${_seppia_i18n_inputs}
      "${CMAKE_SOURCE_DIR}/cmake/GenerateWebUI.cmake"
    COMMENT "Generating serve/web_i18n.h from web/i18n/*.json"
    VERBATIM
  )
  target_sources(seppia_serve PRIVATE "${WEB_UI_H}" "${ADMIN_UI_H}" "${WEB_I18N_H}")
  target_include_directories(seppia_serve PRIVATE "${CMAKE_BINARY_DIR}/generated")
endif()

seppia_static_library(seppia_cli_args_host
  src/cli/args.cpp
  src/cli/serve_args.cpp
)
seppia_link(seppia_cli_args_host PUBLIC
  seppia_engine_host
  seppia_serve
  seppia_text
  seppia_models_common_host
)

if(SEPPIA_ENABLE_CUDA)
  if(SEPPIA_STATIC_CRT)
    set(_seppia_cudart_target CUDA::cudart_static)
  else()
    set(_seppia_cudart_target CUDA::cudart)
  endif()

  seppia_static_library(seppia_core_cuda
    src/core/capacity.cpp
    src/core/dma_batch.cpp
    src/core/graph.cpp
    src/core/heap.cpp
    src/core/memory.cpp
    src/core/uploader.cpp
    src/core/vmm.cpp
  )
  seppia_link(seppia_core_cuda PUBLIC seppia_core_host ${_seppia_cudart_target})
  target_compile_definitions(seppia_core_cuda PUBLIC SEPPIA_HAS_CUDA=1)
  if(SEPPIA_HAS_SM120A_ENABLED)
    get_target_property(_core_cuda_type seppia_core_cuda TYPE)
    if(_core_cuda_type STREQUAL "INTERFACE_LIBRARY")
      target_compile_definitions(seppia_core_cuda INTERFACE ${_seppia_120_defs})
    else()
      target_compile_definitions(seppia_core_cuda PUBLIC ${_seppia_120_defs})
    endif()
  endif()

  seppia_static_library(seppia_kernels_common
    src/kernels/common/l2.cu
    src/kernels/common/nvfp4_quant_120a.cu
  )
  target_link_libraries(seppia_kernels_common PUBLIC seppia_core_cuda)

  seppia_library(seppia_kernels_blas src/kernels/blas)
  seppia_link(seppia_kernels_blas PUBLIC seppia_core_cuda CUDA::cublasLt)

  seppia_static_library(seppia_kernels_dense
    src/kernels/dense/block_gemm_120a.cu
    src/kernels/dense/dequant.cu
    src/kernels/dense/embed.cu
    src/kernels/dense/exl3_dense.cu
    src/kernels/dense/fp8_a16.cu
    src/kernels/dense/gates.cu
    src/kernels/dense/gemv.cu
    src/kernels/dense/gemv_dp4a.cu
    src/kernels/dense/gemv_gated_mix.cu
    src/kernels/dense/gemv_native.cu
    src/kernels/dense/gemv_q8_quant.cu
    src/kernels/dense/gemv_silu.cu
    src/kernels/dense/gemv_swiglu.cu
    src/kernels/dense/gemv_topk.cu
    src/kernels/dense/grouped_proj.cu
    src/kernels/dense/mix.cu
    src/kernels/dense/mix_fused_l2.cu
    src/kernels/dense/mx_decode.cu
    src/kernels/dense/nvfp4_quant_120a.cu
    src/kernels/dense/q8_tc_gemm.cu
    src/kernels/dense/router.cu
    src/kernels/dense/rows.cu
    src/kernels/dense/s8tc.cu
    src/kernels/dense/s8tc_fused.cu
    src/kernels/dense/s8tc_repack.cu
    src/kernels/dense/s8tc_tiled.cu
    src/kernels/dense/s8tc_topk_stage1.cu
    src/kernels/dense/s8tc_topk_wide.cu
    src/kernels/dense/small_gemm.cu
    src/kernels/dense/w8a8_gemm.cu
  )
  seppia_link(seppia_kernels_dense PUBLIC seppia_kernels_common seppia_core_cuda)

  seppia_library(seppia_kernels_control src/kernels/control)
  seppia_link(seppia_kernels_control PUBLIC seppia_kernels_common seppia_core_cuda)

  seppia_static_library(seppia_kernels_moe
    src/kernels/moe/cache.cu
    src/kernels/moe/down.cu
    src/kernels/moe/down_120a.cu
    src/kernels/moe/down_kquant.cu
    src/kernels/moe/exl3_decode.cu
    src/kernels/moe/exl3_prefill.cu
    src/kernels/moe/iq_dp4a.cu
    src/kernels/moe/lora.cu
    src/kernels/moe/mxfp4_decode.cu
    src/kernels/moe/nvfp4_bf16tc.cu
    src/kernels/moe/nvfp4_bf16tc_120a.cu
    src/kernels/moe/repack.cu
    src/kernels/moe/route.cu
    src/kernels/moe/s8tc_down.cu
    src/kernels/moe/s8tc_up.cu
    src/kernels/moe/spill_ring.cu
    src/kernels/moe/up.cu
    src/kernels/moe/up_120a.cu
    src/kernels/moe/up_kquant.cu
    src/kernels/moe/wgemm.cu
    src/kernels/moe/wgemm_120a.cu
    src/kernels/moe/wgemm_mxfp4_120a.cu
    src/kernels/moe/wgemm_mxfp8_120a.cu
    src/kernels/moe/wgemm_fp8.cu
    src/kernels/moe/wgemm_int8.cu
    src/kernels/moe/wgemm_q8.cu
  )
  seppia_link(seppia_kernels_moe PUBLIC seppia_kernels_common seppia_core_cuda)

  seppia_static_library(seppia_kernels_head
    src/kernels/head/bitmask.cu
    src/kernels/head/penalties.cu
    src/kernels/head/pruned_unembed.cu
    src/kernels/head/radix.cu
    src/kernels/head/select.cu
    src/kernels/head/slots.cu
    src/kernels/head/topk_lm_head.cu
  )
  target_link_libraries(seppia_kernels_head PUBLIC seppia_kernels_common seppia_core_cuda)

  seppia_static_library(seppia_kernels_attn
    src/kernels/attn/decode_lb.cu
    src/kernels/attn/decode_m1.cu
    src/kernels/attn/decode_paged.cu
    src/kernels/attn/decode_seal.cu
    src/kernels/attn/decode_seal_low.cu
    src/kernels/attn/decode_tc.cu
    src/kernels/attn/dispatch.cpp
    src/kernels/attn/gqa_decode.cu
    src/kernels/attn/gqa_decode_paged.cu
    src/kernels/attn/gqa_decode_tc.cu
    src/kernels/attn/gqa_pack.cu
    src/kernels/attn/gqa_pack_paged.cu
    src/kernels/attn/gqa_prefill.cu
    src/kernels/attn/gqa_prefill_seal.cu
    src/kernels/attn/gqa_prefill_sparse.cu
    src/kernels/attn/gqa_prefill_sparse_120a.cu
    src/kernels/attn/kv_resident.cu
    src/kernels/attn/mla_decode.cu
    src/kernels/attn/mla_pack.cu
    src/kernels/attn/mla_prefill.cu
    src/kernels/attn/pack_paged.cu
    src/kernels/attn/prefill.cu
    src/kernels/attn/prefill_lb.cu
    src/kernels/attn/prefill_seal.cu
    src/kernels/attn/qsa_append.cu
    src/kernels/attn/qsa_score.cu
    src/kernels/attn/qsa_select.cu
    src/kernels/attn/qsa_select_120a.cu
    src/kernels/attn/seal_pack.cu
    src/kernels/attn/sparse_indexer.cu
  )
  target_link_libraries(seppia_kernels_attn PUBLIC seppia_kernels_common seppia_core_cuda)

  seppia_static_library(seppia_kernels_norm
    src/kernels/norm/mhc.cu
    src/kernels/norm/norm.cu
  )
  target_link_libraries(seppia_kernels_norm PUBLIC seppia_kernels_common seppia_core_cuda)

  seppia_static_library(seppia_kernels_rope
    src/kernels/rope/rope.cu
  )
  target_link_libraries(seppia_kernels_rope PUBLIC seppia_kernels_common seppia_core_cuda)

  seppia_static_library(seppia_kernels_gdn
    src/kernels/gdn/conv1d.cu
    src/kernels/gdn/norm_gated.cu
    src/kernels/gdn/prefill.cu
    src/kernels/gdn/recurrent.cu
    src/kernels/gdn/slots.cu
    src/kernels/gdn/slots_commit.cu
  )
  target_link_libraries(seppia_kernels_gdn PUBLIC seppia_kernels_common seppia_core_cuda)

  seppia_static_library(seppia_lora
    src/lora/fold.cu
  )
  target_link_libraries(seppia_lora PUBLIC
    seppia_lora_host
    seppia_kernels_blas
    seppia_kernels_common
    seppia_core_cuda
  )

  seppia_static_library(seppia_nn
    src/nn/attn.cpp
    src/nn/embedding.cpp
    src/nn/head.cpp
    src/nn/linear.cpp
    src/nn/mla.cpp
    src/nn/mlp.cpp
    src/nn/moe.cpp
    src/nn/norm.cpp
  )
  target_link_libraries(seppia_nn PUBLIC
    seppia_kernels_norm
    seppia_kernels_rope
    seppia_kernels_dense
    seppia_kernels_blas
    seppia_kernels_attn
    seppia_kernels_moe
    seppia_kernels_head
    seppia_core_cuda
  )

  seppia_static_library(seppia_edit
    src/edit/upload.cpp
  )
  seppia_link(seppia_edit PUBLIC seppia_edit_host seppia_core_cuda)

  seppia_static_library(seppia_gpu_cuda
    src/gpu/cluster_probe.cu
    src/gpu/device.cpp
    src/gpu/vram.cpp
  )
  seppia_link(seppia_gpu_cuda PUBLIC seppia_gpu_host seppia_core_cuda)
  seppia_link(seppia_gpu_cuda PRIVATE seppia_kernels_common)

  seppia_static_library(seppia_models_common
    src/models/common/dflash2/forward.cpp
    src/models/common/dflash2/graph.cpp
    src/models/common/dflash2/load.cpp
    src/models/common/dflash2/slots.cpp
    src/models/common/dflash2/kernels/attn.cu
    src/models/common/dflash2/kernels/gemv.cu
    src/models/common/dflash2/kernels/q4_topk.cu
    src/models/common/dflash2/kernels/select_walk.cu
    src/models/common/dflash2/kernels/select_tree.cu
    src/models/common/elastic_vmm.cpp
    src/models/common/kv_resident.cpp
    src/models/common/exl3_load.cpp
    src/models/common/expert_tier.cpp
    src/models/common/host_table_uva.cpp
    src/models/common/hybrid/kernels/ops.cu
    src/models/common/logprob_capture.cpp
    src/models/common/sampler.cpp
    src/models/common/stage.cpp
    src/models/common/spec/make.cpp
    src/models/common/spec/mtp_pool.cpp
    src/models/common/spec/suffix_drafter.cpp
    src/models/common/spill/forward.cpp
    src/models/common/vision/host.cpp
    src/models/common/vision/vit_merger.cpp
    src/models/common/vision/kernels/vit_merger.cu
    src/models/common/vram_reclaim.cpp
  )
  target_compile_definitions(seppia_models_common PUBLIC SEPPIA_HAS_CUDA=1)
  target_link_libraries(seppia_models_common PUBLIC
    seppia_models_common_host
    seppia_gpu_cuda
    seppia_edit
    seppia_nn
  )

  seppia_static_library(seppia_model_inkling2
    src/models/inkling2/batch.cpp
    src/models/inkling2/dspark/forward.cpp
    src/models/inkling2/dspark/load.cpp
    src/models/inkling2/forward.cpp
    src/models/inkling2/inkling2.cpp
    src/models/inkling2/load.cpp
    src/models/inkling2/spec.cpp
    src/models/inkling2/state.cpp
    src/models/inkling2/vision.cpp
    src/models/inkling2/kernels/draft/attention.cu
    src/models/inkling2/kernels/draft/block.cu
    src/models/inkling2/kernels/draft/fold.cu
    src/models/inkling2/kernels/draft/markov.cu
    src/models/inkling2/kernels/vision/vision.cu
  )
  target_link_libraries(seppia_model_inkling2 PUBLIC
    seppia_model_inkling2_host
    seppia_models_common
    seppia_models_registry_host
    seppia_kernels_control
    seppia_lora
  )

  set(DRAFT_SHORTLIST_INC "${CMAKE_BINARY_DIR}/generated/models/inkling2/shortlist.inc")
  add_custom_command(
    OUTPUT "${DRAFT_SHORTLIST_INC}"
    COMMAND ${CMAKE_COMMAND}
      -DINPUT=${CMAKE_SOURCE_DIR}/src/models/inkling2/shortlist.bin
      -DOUTPUT=${DRAFT_SHORTLIST_INC}
      -P ${CMAKE_SOURCE_DIR}/cmake/GenerateShortlist.cmake
    DEPENDS
      "${CMAKE_SOURCE_DIR}/src/models/inkling2/shortlist.bin"
      "${CMAKE_SOURCE_DIR}/cmake/GenerateShortlist.cmake"
    COMMENT "Generating shortlist.inc from shortlist.bin"
    VERBATIM
  )
  target_sources(seppia_model_inkling2 PRIVATE "${DRAFT_SHORTLIST_INC}")
  target_include_directories(seppia_model_inkling2 PRIVATE "${CMAKE_BINARY_DIR}/generated")

  seppia_static_library(seppia_tier_cuda
    src/tier/host_ram.cpp
    src/tier/make.cpp
  )
  seppia_link(seppia_tier_cuda PUBLIC seppia_tier_host seppia_core_cuda)

  seppia_static_library(seppia_model_qwen35
    src/models/qwen35/batch.cpp
    src/models/qwen35/forward.cpp
    src/models/qwen35/load.cpp
    src/models/qwen35/mtp/forward.cpp
    src/models/qwen35/mtp/load.cpp
    src/models/qwen35/mtp/slots.cpp
    src/models/qwen35/qwen35.cpp
    src/models/qwen35/state.cpp
  )
  target_link_libraries(seppia_model_qwen35 PUBLIC
    seppia_model_qwen35_host
    seppia_models_common
    seppia_models_registry_host
    seppia_lora
    seppia_kernels_gdn
    seppia_kernels_control
  )

  seppia_static_library(seppia_model_qwen4
    src/models/qwen4/batch.cpp
    src/models/qwen4/state.cpp
    src/models/qwen4/forward.cpp
    src/models/qwen4/kernels/hc_cluster.cu
    src/models/qwen4/kernels/ops.cu
    src/models/qwen4/kernels/slots.cu
    src/models/qwen4/load.cpp
    src/models/qwen4/mtp/forward.cpp
    src/models/qwen4/mtp/load.cpp
    src/models/qwen4/mtp/slots.cpp
    src/models/qwen4/qwen4.cpp
    src/models/qwen4/spec.cpp
  )
  target_link_libraries(seppia_model_qwen4 PUBLIC
    seppia_model_qwen4_host
    seppia_models_common
    seppia_models_registry_host
    seppia_lora
    seppia_kernels_gdn
    seppia_kernels_control
  )

  seppia_static_library(seppia_model_deepseek
    src/models/deepseek/deepseek.cpp
    src/models/deepseek/dspark/forward.cpp
    src/models/deepseek/dspark/load.cpp
    src/models/deepseek/engram.cpp
    src/models/deepseek/forward.cpp
    src/models/deepseek/load.cpp
    src/models/deepseek/state.cpp
    src/models/deepseek/vision.cpp
    src/models/deepseek/kernels/dspark.cu
    src/models/deepseek/kernels/engram.cu
    src/models/deepseek/kernels/vision.cu
  )
  target_link_libraries(seppia_model_deepseek PUBLIC
    seppia_model_deepseek_host
    seppia_models_common
    seppia_models_registry_host
    seppia_lora
    seppia_nn
    seppia_image
  )
  target_link_libraries(seppia_model_deepseek PRIVATE nlohmann_json::nlohmann_json)

  seppia_static_library(seppia_model_nemochonk
    src/models/nemochonk/batch.cpp
    src/models/nemochonk/decode.cpp
    src/models/nemochonk/load.cpp
    src/models/nemochonk/mtp/forward.cpp
    src/models/nemochonk/mtp/load.cpp
    src/models/nemochonk/mtp/slots.cpp
    src/models/nemochonk/nemochonk.cpp
    src/models/nemochonk/prefill.cpp
    src/models/nemochonk/spec.cpp
    src/models/nemochonk/state.cpp
    src/models/nemochonk/vision.cpp
    src/models/nemochonk/kernels/gdp.cu
    src/models/nemochonk/kernels/gdp_wy.cu
    src/models/nemochonk/kernels/vision.cu
    src/models/nemochonk/kernels/wide_residual.cu
  )
  target_link_libraries(seppia_model_nemochonk PUBLIC
    seppia_model_nemochonk_host
    seppia_models_common
    seppia_models_registry_host
    seppia_lora
    seppia_kernels_gdn
    seppia_kernels_control
    seppia_image
  )
  target_link_libraries(seppia_model_nemochonk PRIVATE nlohmann_json::nlohmann_json)

  seppia_static_library(seppia_model_muse_glimmer
    src/models/muse_glimmer/batch.cpp
    src/models/muse_glimmer/forward.cpp
    src/models/muse_glimmer/kernels/ops.cu
    src/models/muse_glimmer/load.cpp
    src/models/muse_glimmer/muse_glimmer.cpp
    src/models/muse_glimmer/spec.cpp
    src/models/muse_glimmer/state.cpp
    src/models/muse_glimmer/vision.cpp
  )
  target_link_libraries(seppia_model_muse_glimmer PUBLIC
    seppia_model_muse_glimmer_host
    seppia_models_common
    seppia_models_registry_host
    seppia_lora
    seppia_nn
    seppia_image
  )

  seppia_static_library(seppia_engine_cuda
    src/engine/live.cpp
    src/engine/validate.cpp
  )
  target_include_directories(seppia_engine_cuda PRIVATE "${CMAKE_BINARY_DIR}/generated")
  seppia_link(seppia_engine_cuda PUBLIC
    seppia_engine_host
    seppia_edit
    seppia_tier_cuda
    seppia_gpu_cuda
    seppia_models_common
    ${seppia_family_runtimes}
  )

  if(SEPPIA_BUILD_CLI)
    add_executable(seppia
      src/cli/banner.cpp
      src/cli/bench.cpp
      src/cli/bench_suite.cpp
      src/cli/doctor.cpp
      src/cli/doctor_core.cpp
      src/cli/history.cpp
      src/cli/hud.cpp
      src/cli/main.cpp
      src/cli/models_preset.cpp
      src/cli/opencode.cpp
      src/cli/plan.cpp
      src/cli/plan_core.cpp
      src/cli/ppl.cpp
      src/cli/ppl_eval.cpp
      src/cli/sampling_defaults.cpp
      src/cli/serve.cpp
      src/cli/sfumato_ui.cpp
      src/cli/suffix_build.cpp
      src/cli/validate.cpp
      src/cli/validate_core.cpp
      src/cli/warm.cpp
      src/cli/warmup.cpp
    )
    target_include_directories(seppia PRIVATE
      ${PROJECT_SOURCE_DIR}/include
      ${PROJECT_SOURCE_DIR}/src
    )
    target_link_libraries(seppia PRIVATE
      seppia_cli_args_host
      seppia_serve
      seppia_text
      seppia_image
      seppia_engine_cuda
    )
    if(WIN32)
      target_sources(seppia PRIVATE src/cli/seppia.manifest)
      target_link_libraries(seppia PRIVATE ws2_32)
    elseif(UNIX AND NOT APPLE)
      set_target_properties(seppia PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN/../lib;$ORIGIN"
      )
    endif()
    seppia_apply_warnings(seppia)
    install(TARGETS seppia RUNTIME DESTINATION bin COMPONENT cli)
  endif()
endif()

add_library(seppia_headers INTERFACE)
set_target_properties(seppia_headers PROPERTIES EXPORT_NAME headers)
target_compile_features(seppia_headers INTERFACE cxx_std_20)
target_compile_definitions(seppia_headers INTERFACE $<$<PLATFORM_ID:Windows>:NOMINMAX>)
target_include_directories(seppia_headers INTERFACE
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
add_library(seppia::headers ALIAS seppia_headers)

add_library(seppia_sdk INTERFACE)
set_target_properties(seppia_sdk PROPERTIES
  EXPORT_NAME sdk
  INTERFACE_SEPPIA_SDK_ABI "${PROJECT_VERSION}"
  COMPATIBLE_INTERFACE_STRING SEPPIA_SDK_ABI
)
target_link_libraries(seppia_sdk INTERFACE
  seppia_headers
  seppia_core_host
  seppia_weights
  seppia_gpu_host
  seppia_edit_host
  seppia_tier_host
)
add_library(seppia::sdk ALIAS seppia_sdk)

if(NOT SEPPIA_STATIC_CRT)
  install(DIRECTORY include/seppia DESTINATION ${CMAKE_INSTALL_INCLUDEDIR} COMPONENT sdk)
  install(TARGETS
    seppia_headers
    seppia_sdk
    seppia_core_host
    seppia_weights
    seppia_gpu_host
    seppia_edit_host
    seppia_tier_host
    seppia_third_party_spdlog
    EXPORT SeppiaTargets
    COMPONENT sdk
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  )
  install(EXPORT SeppiaTargets
    FILE SeppiaTargets.cmake
    NAMESPACE seppia::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Seppia
    COMPONENT sdk
  )
  configure_package_config_file(
    cmake/SeppiaConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/SeppiaConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Seppia
  )
  write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/SeppiaConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY ExactVersion
  )
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/SeppiaConfig.cmake"
                "${CMAKE_CURRENT_BINARY_DIR}/SeppiaConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Seppia
    COMPONENT sdk
  )
else()
  install(CODE "
    if(CMAKE_INSTALL_COMPONENT STREQUAL \"sdk\")
      message(FATAL_ERROR \"COMPONENT sdk cannot be installed from a SEPPIA_STATIC_CRT=ON (/MT) build; rebuild with -DSEPPIA_STATIC_CRT=OFF (/MD).\")
    endif()
  " COMPONENT sdk)
endif()
install(FILES LICENSE THIRD_PARTY_NOTICES.txt DESTINATION . COMPONENT cli)

if(SEPPIA_BUILD_TESTS)
  enable_testing()

  add_custom_target(seppia_cpu_tests)

  find_program(SEPPIA_CBMC_EXECUTABLE cbmc)
  find_program(SEPPIA_PYTHON_EXECUTABLE NAMES python3 python)
  if(SEPPIA_PYTHON_EXECUTABLE)
    add_custom_target(check_owner_matrix
      COMMAND "${SEPPIA_PYTHON_EXECUTABLE}" scripts/check_owner_matrix.py
              --work-dir "${CMAKE_BINARY_DIR}"
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
      SOURCES scripts/check_owner_matrix.py tests/cpu/models/owner_peak/family.cpp
              tests/cpu/models/owner_peak/open.cpp
      VERBATIM)
  endif()
  if(SEPPIA_CBMC_EXECUTABLE AND SEPPIA_PYTHON_EXECUTABLE)
    add_custom_target(prove_memory_layout
      COMMAND "${SEPPIA_PYTHON_EXECUTABLE}" scripts/prove_memory_layout.py
              --cbmc "${SEPPIA_CBMC_EXECUTABLE}"
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
      SOURCES tests/formal/memory_cost.cpp include/seppia/memory_cost.h
      VERBATIM)
  endif()
  if(SEPPIA_ENABLE_CUDA)
    add_custom_target(seppia_l0_tests)
    add_custom_target(seppia_l1_tests)
  endif()

  add_library(seppia_test_support INTERFACE)
  target_include_directories(seppia_test_support INTERFACE
    ${PROJECT_SOURCE_DIR}/tests/common
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
  )

  add_library(seppia_contract_runtime STATIC tests/common/contract_runtime.cpp)
  target_link_libraries(seppia_contract_runtime PUBLIC seppia_test_support seppia_engine_host seppia_image)
  seppia_apply_warnings(seppia_contract_runtime)

  include("${CMAKE_CURRENT_LIST_DIR}/cmake/SeppiaTargets.cmake")

  seppia_add_test(cpu core_admission tests/cpu/core/admission.cpp seppia_core_host MT)
  seppia_add_test(cpu sdk_headers_abi tests/cpu/core/sdk_headers_abi.cpp seppia::sdk)
  seppia_add_test(cpu core_dma_batch_alias tests/cpu/core/dma_batch_alias.cpp seppia_core_host MT)
  seppia_add_test(cpu core_nvml_fault tests/cpu/core/nvml_fault.cpp seppia_core_host MT)
  seppia_add_test(cpu core_parse_math tests/cpu/core/parse_math.cpp seppia_core_host)
  seppia_add_test(cpu core_convert tests/cpu/core/convert.cpp seppia_core_host)
  seppia_add_test(cpu core_safetensors tests/cpu/core/safetensors.cpp seppia_core_host)
  seppia_add_test(cpu core_gguf tests/cpu/core/gguf.cpp seppia_core_host)
  seppia_add_test(cpu core_pack_v3 tests/cpu/core/pack_v3.cpp seppia_core_host)
  seppia_add_test(cpu core_checkpoint_multipart tests/cpu/core/checkpoint_multipart.cpp
                  seppia_models_registry_host seppia_models_common_host seppia_text seppia_core_host)
  seppia_add_test(cpu core_load_plan_cpu tests/cpu/core/load_plan.cpp seppia_core_host MT)
  seppia_add_test(cpu core_layout_pack tests/cpu/core/layout_pack.cpp seppia_core_host)
  seppia_add_test(cpu cache_layout tests/cpu/models/cache_layout.cpp seppia_core_host)
  seppia_add_test(cpu core_os_memory tests/cpu/core/os_memory.cpp seppia_core_host MT)
  seppia_add_test(cpu core_os_net tests/cpu/core/os_net.cpp seppia_core_host MT)
  seppia_add_test(cpu core_url tests/cpu/core/url.cpp seppia_contract_runtime seppia_serve seppia_models_common_host httplib::httplib nlohmann_json::nlohmann_json MT)
  seppia_add_test(cpu weights_policy tests/cpu/weights/policy.cpp seppia_weights)
  seppia_add_test(cpu gpu_fit tests/cpu/gpu/fit.cpp seppia_gpu_host MT)
  seppia_add_test(cpu gpu_placement tests/cpu/gpu/placement.cpp seppia_gpu_host MT)
  seppia_add_test(cpu ledger_origins tests/cpu/gpu/frontier.cpp seppia_gpu_host)
  seppia_add_test(cpu placement_frontier
    COMMAND "${SEPPIA_PYTHON_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/cpu/gpu/frontier.py"
            "$<TARGET_FILE:test_ledger_origins>"
    TIMEOUT 360)
  seppia_add_test(cpu gpu_profile tests/cpu/gpu/profile.cpp seppia_gpu_host MT)
  seppia_add_test(cpu gpu_kv_mapping tests/cpu/gpu/kv_mapping.cpp seppia_gpu_host seppia_engine_host MT)
  seppia_add_test(cpu gpu_host_kv_budget_matrix tests/cpu/gpu/host_kv_budget_matrix.cpp seppia_gpu_host nlohmann_json::nlohmann_json MT)
  seppia_add_test(cpu gpu_wsl2_wddm_matrix tests/cpu/gpu/wsl2_wddm_matrix.cpp seppia_engine_host seppia_gpu_host MT)
  seppia_add_test(cpu gpu_ple_pin_priority tests/cpu/gpu/ple_pin_priority.cpp seppia_gpu_host seppia_engine_host seppia_models_common_host seppia_models_registry_host seppia_model_qwen4_host MT)
  seppia_add_test(cpu gpu_memory_plan tests/cpu/gpu/memory_plan.cpp seppia_cli_args_host seppia_gpu_host seppia_engine_host seppia_models_common_host seppia_models_registry_host ${seppia_family_hosts} seppia_text nlohmann_json::nlohmann_json MT)
  target_sources(test_gpu_memory_plan PRIVATE "${PROJECT_SOURCE_DIR}/src/cli/plan_core.cpp")
  seppia_add_test(cpu gpu_mla_paged_plan tests/cpu/gpu/mla_paged_plan.cpp seppia_gpu_host seppia_models_common_host seppia_models_registry_host ${seppia_family_hosts} seppia_text nlohmann_json::nlohmann_json MT)
  seppia_add_test(cpu gpu_admission_regressions tests/cpu/gpu/admission_regressions.cpp
                  seppia_cli_args_host seppia_gpu_host seppia_engine_host seppia_models_common_host seppia_models_registry_host
                  ${seppia_family_hosts} seppia_text nlohmann_json::nlohmann_json MT)
  target_sources(test_gpu_admission_regressions PRIVATE
                 "${PROJECT_SOURCE_DIR}/src/cli/plan_core.cpp")
  seppia_add_test(cpu models_vision_request tests/cpu/models/vision_request.cpp
                  seppia_models_common_host seppia_models_registry_host seppia_gpu_host)
  seppia_add_test(cpu models_vision_admission tests/cpu/models/vision_admission.cpp
                  seppia_cli_args_host seppia_gpu_host seppia_engine_host seppia_models_common_host seppia_models_registry_host
                  ${seppia_family_hosts} seppia_text nlohmann_json::nlohmann_json MT)
  target_sources(test_models_vision_admission PRIVATE
                 "${PROJECT_SOURCE_DIR}/src/cli/plan_core.cpp")
  if(SEPPIA_ENABLE_CUDA)
    set(_seppia_rm_models_common seppia_models_common)
  else()
    set(_seppia_rm_models_common seppia_models_common_host)
  endif()
  seppia_add_test(cpu release_matrix tests/cpu/gpu/release_matrix.cpp
    seppia_gpu_host seppia_engine_host ${_seppia_rm_models_common}
    seppia_models_registry_host ${seppia_family_hosts}
    seppia_text nlohmann_json::nlohmann_json TIMEOUT 600)
  seppia_add_test(cpu expert_tier_policy tests/cpu/models/expert_tier_policy.cpp seppia_models_common_host seppia_core_host MT)
  seppia_add_test(cpu spill_moe_host tests/cpu/models/spill_moe_host.cpp seppia_models_common_host seppia_core_host MT)
  seppia_add_test(cpu models_spill_all_quants tests/cpu/models/spill_all_quants.cpp seppia_models_common_host seppia_core_host MT)
  seppia_add_test(cpu spill_mxfp4_sparse tests/cpu/models/spill_mxfp4_sparse.cpp seppia_models_common_host seppia_model_nemochonk_host seppia_core_host MT)
  seppia_add_test(cpu kv_math tests/cpu/weights/kv_math.cpp seppia_gpu_host)
  seppia_add_test(cpu tier_host tests/cpu/tier/host.cpp seppia_tier_host MT)
  seppia_add_test(cpu draft_suffix tests/cpu/spec/suffix.cpp seppia_models_common_host seppia_core_host nlohmann_json::nlohmann_json MT)
  target_sources(test_draft_suffix PRIVATE "${PROJECT_SOURCE_DIR}/src/cli/history.cpp")
  seppia_add_test(cpu disk_tier tests/cpu/tier/disk.cpp seppia_tier_host MT)
  seppia_add_test(cpu edit_parser tests/cpu/weights/edit_parser.cpp seppia_edit_host)
  seppia_add_test(cpu model_name_map tests/cpu/models/name_map.cpp seppia_model_inkling2_host)
  seppia_add_test(cpu model_inkling2_gguf tests/cpu/models/inkling2_gguf.cpp seppia_model_inkling2_host seppia_models_registry_host seppia_models_common_host)
  seppia_add_test(cpu model_gguf_shared_loader tests/cpu/models/gguf_shared_loader.cpp seppia_model_inkling2_host seppia_models_common_host seppia_lora_host seppia_edit_host seppia_core_host)
  seppia_add_test(cpu model_nvfp4_reorder tests/cpu/models/nvfp4_reorder.cpp seppia_models_common_host)
  seppia_add_test(cpu qcache tests/cpu/models/qcache.cpp seppia_model_inkling2_host seppia_models_common_host)
  seppia_static_library(seppia_test_synthetic
    tests/common/synthetic/registry.cpp
    ${seppia_synthetic_sources}
  )
  target_include_directories(seppia_test_synthetic PRIVATE
    "${CMAKE_BINARY_DIR}/generated"
    "${PROJECT_SOURCE_DIR}/tests/common"
  )
  target_link_libraries(seppia_test_synthetic PUBLIC
    seppia_test_support
    seppia_models_registry_host
    seppia_text
  )
  target_link_libraries(seppia_test_synthetic PRIVATE
    ${seppia_family_hosts}
    nlohmann_json::nlohmann_json
  )

  seppia_static_library(seppia_test_family_laws_host
    tests/common/family_laws_host.cpp
  )
  target_include_directories(seppia_test_family_laws_host PRIVATE
    "${PROJECT_SOURCE_DIR}/tests/common"
  )
  target_link_libraries(seppia_test_family_laws_host PUBLIC
    seppia_test_synthetic
    seppia_contract_runtime
    seppia_serve
    seppia_models_registry_host
    seppia_text
    httplib::httplib
    nlohmann_json::nlohmann_json
  )

  seppia_add_test(cpu models_registry tests/cpu/models/registry.cpp seppia_models_registry_host seppia_models_common_host seppia_model_deepseek_host)
  seppia_add_test(cpu family_host_contract tests/cpu/models/family_host_contract.cpp
                  seppia_test_family_laws_host seppia_test_synthetic seppia_serve
                  seppia_models_registry_host ${seppia_family_hosts}
                  httplib::httplib nlohmann_json::nlohmann_json RUN_SERIAL)
  seppia_add_test(cpu models_owner_matrix tests/cpu/models/owner_matrix.cpp
                  seppia_engine_host seppia_models_registry_host seppia_models_common_host
                  seppia_gpu_host nlohmann_json::nlohmann_json MT)
  seppia_add_test(cpu models_footprint_conservation tests/cpu/models/footprint_conservation.cpp seppia_models_registry_host seppia_models_common_host seppia_gpu_host nlohmann_json::nlohmann_json TIMEOUT 360)
  seppia_add_test(cpu models_real_repo_layouts tests/cpu/models/real_repo_layouts.cpp seppia_cli_args_host seppia_gpu_host seppia_engine_host seppia_models_registry_host seppia_models_common_host seppia_text nlohmann_json::nlohmann_json MT)
  target_sources(test_models_real_repo_layouts PRIVATE
    "${PROJECT_SOURCE_DIR}/src/cli/plan_core.cpp"
  )
  seppia_add_test(cpu models_plan_live_sidecar_parity tests/cpu/models/plan_live_sidecar_parity.cpp seppia_cli_args_host seppia_gpu_host seppia_engine_host seppia_models_registry_host seppia_models_common_host seppia_model_deepseek_host seppia_text nlohmann_json::nlohmann_json)
  target_sources(test_models_plan_live_sidecar_parity PRIVATE
    "${PROJECT_SOURCE_DIR}/src/cli/plan_core.cpp"
  )
  seppia_add_test(cpu models_exl3_helpers tests/cpu/models/exl3.cpp seppia_models_registry_host seppia_models_common_host seppia_gpu_host)
  seppia_add_test(cpu models_lora tests/cpu/models/lora.cpp seppia_lora_host)
  seppia_add_test(cpu models_qwen35 tests/cpu/models/qwen35.cpp seppia_model_qwen35_host seppia_models_registry_host seppia_models_common_host seppia_gpu_host MT)
  seppia_add_test(cpu models_qwen4 tests/cpu/models/qwen4.cpp seppia_model_qwen4_host seppia_models_registry_host seppia_models_common_host seppia_gpu_host MT)
  seppia_add_test(cpu models_qwen4_ple tests/cpu/models/qwen4_ple.cpp seppia_model_qwen4_host seppia_models_common_host MT)
  seppia_add_test(cpu models_qsa_164k_contracts tests/cpu/models/qsa_164k_contracts.cpp seppia_model_qwen4_host seppia_models_common_host seppia_gpu_host)
  seppia_add_test(cpu models_nemochonk tests/cpu/models/nemochonk.cpp seppia_model_nemochonk_host seppia_models_registry_host seppia_models_common_host seppia_gpu_host seppia_text seppia_image nlohmann_json::nlohmann_json MT)
  seppia_add_test(cpu models_muse_glimmer tests/cpu/models/muse_glimmer.cpp seppia_model_muse_glimmer_host seppia_models_registry_host seppia_models_common_host seppia_gpu_host seppia_text nlohmann_json::nlohmann_json MT)
  seppia_add_test(cpu models_deepseek_probe tests/cpu/models/deepseek_probe.cpp seppia_model_deepseek_host seppia_models_registry_host seppia_models_common_host seppia_gpu_host seppia_text seppia_image nlohmann_json::nlohmann_json)
  seppia_add_test(cpu models_deepseek_engram tests/cpu/models/deepseek_engram.cpp seppia_model_deepseek_host seppia_models_common_host seppia_text MT)
  seppia_add_test(cpu models_logprob_capture tests/cpu/models/logprob_capture.cpp seppia_models_common_host)
  if(SEPPIA_ENABLE_CUDA)
    seppia_add_test(l0 models_logprob_capture_gpu tests/l0/models_logprob_capture_gpu.cpp seppia_models_common seppia_gpu_cuda SANITIZER_KERNEL)
  endif()
  if(SEPPIA_ENABLE_CUDA)
    seppia_add_test(cpu models_dflash2 tests/cpu/models/dflash2.cpp seppia_models_common MT)
    seppia_add_test(cpu dispatch_matrix tests/cpu/nn/dispatch_matrix.cpp seppia_nn MT)
    target_compile_definitions(test_dispatch_matrix PRIVATE SEPPIA_HAS_CUDA=1)
    seppia_add_test(cpu nn_ctx tests/cpu/nn/ctx.cpp seppia_nn MT)
    seppia_add_test(cpu nn_ctx_exactness_invariants tests/cpu/nn/ctx_exactness_invariants.cpp seppia_nn MT)
  else()
    seppia_add_test(cpu models_dflash2 tests/cpu/models/dflash2.cpp seppia_models_common_host MT)
    seppia_add_test(cpu dispatch_matrix tests/cpu/nn/dispatch_matrix.cpp seppia_gpu_host MT)
    seppia_add_test(cpu nn_ctx tests/cpu/nn/ctx.cpp seppia_core_host MT)
    seppia_add_test(cpu nn_ctx_exactness_invariants tests/cpu/nn/ctx_exactness_invariants.cpp seppia_core_host MT)
  endif()
  seppia_add_test(cpu text_pyjson tests/cpu/text/pyjson.cpp seppia_text)
  seppia_add_test(cpu text_tokenizer tests/cpu/text/tokenizer.cpp seppia_text seppia_model_inkling2_host seppia_model_deepseek_host MT)
  seppia_add_test(cpu text_jinja_tokenizer_dos tests/cpu/text/jinja_tokenizer_dos.cpp
                  seppia_cli_args_host seppia_gpu_host seppia_engine_host seppia_models_registry_host seppia_models_common_host
                  seppia_model_qwen4_host seppia_model_inkling2_host seppia_serve seppia_text seppia_core_host
                  nlohmann_json::nlohmann_json RUN_SERIAL)
  target_sources(test_text_jinja_tokenizer_dos PRIVATE
    "${PROJECT_SOURCE_DIR}/src/cli/plan_core.cpp"
  )
  seppia_add_test(cpu text_tekken tests/cpu/text/tekken.cpp seppia_text nlohmann_json::nlohmann_json MT)
  seppia_add_test(cpu text_stream tests/cpu/text/stream.cpp seppia_text seppia_models_registry_host ${seppia_family_hosts})
  seppia_add_test(cpu text_stream_parser tests/cpu/text/stream_parser.cpp seppia_serve seppia_text nlohmann_json::nlohmann_json MT)
  seppia_add_test(cpu text_tool_matrix tests/cpu/text/tool_matrix.cpp seppia_text ${seppia_family_hosts} nlohmann_json::nlohmann_json MT TIMEOUT 360)
  seppia_add_test(cpu text_repeated_invoke_100x tests/cpu/text/repeated_invoke_100x.cpp seppia_text seppia_models_registry_host ${seppia_family_hosts} nlohmann_json::nlohmann_json MT)
  seppia_add_test(cpu text_multiturn_chat_matrix tests/cpu/text/multiturn_chat_matrix.cpp seppia_text ${seppia_family_hosts} nlohmann_json::nlohmann_json MT TIMEOUT 360)
  seppia_add_test(cpu text_grammar tests/cpu/text/grammar.cpp seppia_text seppia_models_registry_host ${seppia_family_hosts} nlohmann_json::nlohmann_json)
  seppia_add_test(cpu image_decode tests/cpu/image/decode.cpp seppia_image)
  seppia_add_test(cpu image_grid tests/cpu/image/grid.cpp seppia_image)
  seppia_add_test(cpu image_bicubic_opencv tests/cpu/image/bicubic_opencv.cpp seppia_image)
  seppia_add_test(cpu engine_options tests/cpu/engine/options.cpp seppia_cli_args_host seppia_engine_host seppia_serve seppia_model_qwen4_host seppia_models_common_host seppia_text nlohmann_json::nlohmann_json MT)
  target_sources(test_engine_options PRIVATE
                 "${PROJECT_SOURCE_DIR}/src/cli/models_preset.cpp"
                 "${PROJECT_SOURCE_DIR}/src/cli/sampling_defaults.cpp"
                 "${PROJECT_SOURCE_DIR}/src/cli/warm.cpp" "${PROJECT_SOURCE_DIR}/src/cli/opencode.cpp")
  seppia_add_test(cpu cli_sampling_defaults tests/cpu/cli/sampling_defaults.cpp seppia_core_host nlohmann_json::nlohmann_json)
  target_sources(test_cli_sampling_defaults PRIVATE "${PROJECT_SOURCE_DIR}/src/cli/sampling_defaults.cpp")
  seppia_add_test(cpu engine_sources tests/cpu/engine/sources.cpp seppia_engine_host MT)
  seppia_add_test(cpu engine_scheduler tests/cpu/engine/scheduler.cpp seppia_contract_runtime seppia_engine_host MT)
  seppia_add_test(cpu engine_loop tests/cpu/engine/loop.cpp seppia_engine_host MT RUN_SERIAL)
  seppia_add_test(cpu seppia_vopr tests/cpu/engine/seppia_vopr.cpp
                  seppia_contract_runtime seppia_engine_host seppia_tier_host seppia_gpu_host
                  seppia_lora_host seppia_models_common_host MT)
  target_compile_definitions(test_seppia_vopr PRIVATE SEPPIA_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
  seppia_add_test(cpu seppia_vopr_mt tests/cpu/engine/seppia_vopr_mt.cpp
                  seppia_contract_runtime seppia_serve seppia_engine_host seppia_tier_host
                  seppia_model_qwen4_host seppia_models_common_host MT)
  seppia_add_test(cpu soak_7day_virtual_clock tests/cpu/engine/soak_7day_virtual_clock.cpp
                  seppia_contract_runtime seppia_serve seppia_engine_host seppia_tier_host
                  seppia_model_qwen4_host seppia_models_common_host MT)
  seppia_add_test(cpu sealkv_split_evict tests/cpu/engine/sealkv_split_evict.cpp
                  seppia_engine_host seppia_tier_host MT)
  seppia_add_test(cpu elastic_vmm_invariants tests/cpu/models/elastic_vmm_invariants.cpp
                  seppia_gpu_host seppia_engine_host seppia_models_common_host seppia_tier_host MT TIMEOUT 180)
  seppia_add_test(cpu planner_properties tests/cpu/gpu/planner_properties.cpp
                  seppia_gpu_host seppia_engine_host seppia_models_common_host
                  seppia_models_registry_host ${seppia_family_hosts}
                  seppia_text nlohmann_json::nlohmann_json MT TIMEOUT 360 PROCESSORS 4)
  seppia_add_test(cpu planner_exhaustive
    COMMAND test_planner_properties --exhaustive
    TIMEOUT 480 PROCESSORS 4)
  seppia_add_test(cpu mixed_prefill_decode_fairness tests/cpu/engine/mixed_prefill_decode_fairness.cpp
                  seppia_contract_runtime seppia_serve seppia_engine_host seppia_models_common_host seppia_model_qwen4_host
                  httplib::httplib nlohmann_json::nlohmann_json MT RUN_SERIAL)
  seppia_add_test(cpu kv_reuse_3tier_fuzz tests/cpu/engine/kv_reuse_3tier_fuzz.cpp
                  seppia_engine_host seppia_models_common_host seppia_tier_host MT)
  seppia_add_test(cpu vision_matrix_and_edges tests/cpu/image/vision_matrix_and_edges.cpp
                  seppia_contract_runtime seppia_serve seppia_image seppia_engine_host seppia_models_common_host
                  seppia_model_qwen4_host seppia_model_nemochonk_host seppia_model_deepseek_host
                  httplib::httplib nlohmann_json::nlohmann_json MT)
  seppia_add_test(cpu tool_parser_fuzz tests/cpu/text/tool_parser_fuzz.cpp
                  seppia_text seppia_models_common_host ${seppia_family_hosts}
                  nlohmann_json::nlohmann_json)
  seppia_add_test(cpu edit_lora_steering_invariants tests/cpu/weights/edit_lora_steering_invariants.cpp
                  seppia_contract_runtime seppia_serve seppia_edit_host seppia_lora_host seppia_tier_host
                  seppia_models_common_host seppia_model_qwen4_host
                  httplib::httplib nlohmann_json::nlohmann_json MT)
  seppia_add_test(cpu runtime_contracts tests/cpu/engine/runtime_contracts.cpp
                  seppia_gpu_host seppia_engine_host seppia_models_common_host seppia_model_qwen4_host seppia_serve seppia_tier_host nlohmann_json::nlohmann_json MT)
  target_sources(test_runtime_contracts PRIVATE
    "${PROJECT_SOURCE_DIR}/src/cli/banner.cpp"
    "${PROJECT_SOURCE_DIR}/src/cli/sfumato_ui.cpp"
  )
  seppia_add_test(cpu scheduler_fairness_invariants tests/cpu/engine/scheduler_fairness_invariants.cpp
                  seppia_engine_host MT RUN_SERIAL)
  seppia_add_test(cpu grammar_async_spec_tsan tests/cpu/engine/grammar_async_spec_tsan.cpp
                  seppia_engine_host seppia_text seppia_model_qwen4_host nlohmann_json::nlohmann_json MT)
  seppia_add_test(cpu models_kv_pool tests/cpu/models/kv_pool.cpp seppia_engine_host MT RUN_SERIAL)
  seppia_add_test(cpu models_kv_resident_mirror tests/cpu/models/kv_resident_mirror.cpp seppia_models_common_host MT)
  seppia_add_test(cpu spec_auto_budget tests/cpu/spec/auto_budget.cpp seppia_models_common_host MT)
  seppia_add_test(cpu spec_policy tests/cpu/spec/policy.cpp seppia_models_common_host MT)
  seppia_add_test(cpu tree_spec_host tests/cpu/spec/tree_spec.cpp seppia_core_host)
  seppia_add_test(cpu fastpath_contracts tests/cpu/engine/fastpath_contracts.cpp seppia_contract_runtime seppia_cli_args_host seppia_engine_host seppia_serve seppia_models_common_host ${seppia_family_hosts} seppia_text httplib::httplib nlohmann_json::nlohmann_json MT)
  seppia_add_test(cpu engine_contracts tests/cpu/engine/contracts.cpp seppia_models_common_host seppia_core_host)
  seppia_add_test(cpu core_log_json tests/cpu/core/log_json.cpp seppia_core_host nlohmann_json::nlohmann_json MT)
  seppia_add_test(cpu serve_stats_http tests/cpu/serve/stats_http.cpp seppia_contract_runtime seppia_serve httplib::httplib nlohmann_json::nlohmann_json MT TIMEOUT 180)
  seppia_add_test(cpu serve_route_contract tests/cpu/serve/route_contract.cpp seppia_contract_runtime seppia_serve httplib::httplib nlohmann_json::nlohmann_json MT)
  seppia_add_test(cpu serve_openai_spec tests/cpu/serve/openai_spec.cpp seppia_contract_runtime seppia_serve seppia_models_common_host seppia_models_registry_host httplib::httplib nlohmann_json::nlohmann_json MT RUN_SERIAL TIMEOUT 180)
  seppia_add_test(cpu serve_http_torture tests/cpu/serve/http_torture.cpp seppia_contract_runtime seppia_serve httplib::httplib nlohmann_json::nlohmann_json MT)
  seppia_add_test(cpu serve_opencode_and_admin_torture tests/cpu/serve/opencode_and_admin_torture.cpp seppia_contract_runtime seppia_serve seppia_model_qwen4_host httplib::httplib nlohmann_json::nlohmann_json MT RUN_SERIAL)
  seppia_add_test(cpu serve_tool_matrix tests/cpu/serve/tool_matrix.cpp seppia_contract_runtime seppia_serve seppia_model_nemochonk_host seppia_model_qwen4_host httplib::httplib nlohmann_json::nlohmann_json MT RUN_SERIAL TIMEOUT 180)
  seppia_add_test(cpu serve_multiturn_chat_matrix tests/cpu/serve/multiturn_chat_matrix.cpp seppia_contract_runtime seppia_serve seppia_model_nemochonk_host seppia_model_qwen4_host httplib::httplib nlohmann_json::nlohmann_json MT)
  seppia_add_test(cpu serve_vision_kv_reuse tests/cpu/serve/vision_kv_reuse.cpp seppia_contract_runtime seppia_serve seppia_engine_host seppia_image ${seppia_family_hosts} httplib::httplib nlohmann_json::nlohmann_json MT)
  seppia_add_test(cpu serve_router tests/cpu/serve/router.cpp seppia_contract_runtime seppia_serve seppia_model_qwen4_host seppia_model_inkling2_host MT)
  seppia_add_test(cpu serve_async_sse tests/cpu/serve/async_sse.cpp seppia_contract_runtime seppia_serve seppia_model_qwen4_host seppia_model_inkling2_host httplib::httplib nlohmann_json::nlohmann_json MT RUN_SERIAL)
  seppia_add_test(cpu serve_metrics tests/cpu/serve/metrics.cpp seppia_contract_runtime seppia_serve seppia_model_qwen4_host seppia_model_inkling2_host httplib::httplib nlohmann_json::nlohmann_json MT)
  seppia_add_test(cpu serve_admin tests/cpu/serve/admin.cpp seppia_contract_runtime seppia_serve seppia_model_qwen4_host seppia_model_inkling2_host httplib::httplib nlohmann_json::nlohmann_json MT)
  seppia_add_test(cpu serve_stats_history tests/cpu/serve/stats_history.cpp seppia_contract_runtime seppia_serve seppia_models_common_host httplib::httplib nlohmann_json::nlohmann_json MT)
  seppia_add_test(cpu serve_trace tests/cpu/serve/trace.cpp seppia_serve nlohmann_json::nlohmann_json MT)
  seppia_add_test(cpu serve_i18n tests/cpu/serve/i18n.cpp seppia_serve nlohmann_json::nlohmann_json)
  target_include_directories(test_serve_i18n PRIVATE "${CMAKE_BINARY_DIR}/generated")
  seppia_add_test(cpu concurrency tests/cpu/engine/concurrency.cpp seppia_contract_runtime seppia_serve seppia_tier_host seppia_models_common_host seppia_model_inkling2_host seppia_model_qwen4_host seppia_model_deepseek_host httplib::httplib nlohmann_json::nlohmann_json MT RUN_SERIAL TIMEOUT 180)
  seppia_add_test(cpu quant_concurrency tests/cpu/weights/quant_concurrency.cpp seppia_models_common_host MT)
  seppia_add_test(cpu quant_host_contract tests/cpu/weights/quant_host_contract.cpp seppia_gpu_host seppia_core_host MT)
  seppia_add_test(cpu stack_headroom tests/cpu/core/stack_headroom.cpp seppia_cli_args_host seppia_serve seppia_engine_host seppia_model_inkling2_host seppia_model_qwen4_host seppia_model_deepseek_host seppia_models_common_host seppia_text nlohmann_json::nlohmann_json MT)
  seppia_add_test(cpu fuzz_corpus_replay tests/fuzz/fuzz_corpus_replay.cpp seppia_contract_runtime seppia_serve seppia_image seppia_tier_host seppia_text seppia_core_host httplib::httplib nlohmann_json::nlohmann_json MT)
  target_compile_definitions(test_fuzz_corpus_replay PRIVATE SEPPIA_FUZZ_CORPUS_DIR="${PROJECT_SOURCE_DIR}/tests/fuzz/corpus")
  seppia_add_test(cpu bench_suite tests/cpu/cli/bench_suite.cpp seppia_contract_runtime seppia_engine_host seppia_text nlohmann_json::nlohmann_json)
  target_sources(test_bench_suite PRIVATE "${PROJECT_SOURCE_DIR}/src/cli/bench_suite.cpp")
  seppia_add_test(cpu cli_ppl tests/cpu/cli/ppl.cpp seppia_core_host nlohmann_json::nlohmann_json)
  seppia_add_test(cpu cli_banner tests/cpu/cli/banner.cpp seppia_cli_args_host seppia_gpu_host seppia_engine_host seppia_models_common_host seppia_model_qwen4_host seppia_model_inkling2_host seppia_text nlohmann_json::nlohmann_json)
  target_sources(test_cli_banner PRIVATE
    "${PROJECT_SOURCE_DIR}/src/cli/banner.cpp"
    "${PROJECT_SOURCE_DIR}/src/cli/plan_core.cpp"
    "${PROJECT_SOURCE_DIR}/src/cli/sfumato_ui.cpp"
  )
  seppia_add_test(cpu cli_hud tests/cpu/cli/hud.cpp seppia_core_host seppia_serve)
  target_sources(test_cli_hud PRIVATE
    "${PROJECT_SOURCE_DIR}/src/cli/sfumato_ui.cpp"
    "${PROJECT_SOURCE_DIR}/src/cli/banner.cpp"
    "${PROJECT_SOURCE_DIR}/src/cli/hud.cpp"
  )
  seppia_add_test(cpu cli_flag_contract tests/cpu/cli/flag_contract.cpp seppia_cli_args_host seppia_engine_host seppia_serve seppia_core_host nlohmann_json::nlohmann_json MT)
  seppia_add_test(cpu cli_subcommands_contract tests/cpu/cli/subcommands_contract.cpp
                  seppia_cli_args_host seppia_gpu_host seppia_engine_host seppia_serve seppia_models_registry_host
                  seppia_models_common_host ${seppia_family_hosts} seppia_text
                  nlohmann_json::nlohmann_json MT)
  target_sources(test_cli_subcommands_contract PRIVATE
    "${PROJECT_SOURCE_DIR}/src/cli/models_preset.cpp"
    "${PROJECT_SOURCE_DIR}/src/cli/sampling_defaults.cpp"
    "${PROJECT_SOURCE_DIR}/src/cli/ppl_eval.cpp"
    "${PROJECT_SOURCE_DIR}/src/cli/validate_core.cpp"
    "${PROJECT_SOURCE_DIR}/src/cli/doctor_core.cpp"
  )
  target_compile_definitions(test_cli_subcommands_contract PRIVATE
    SEPPIA_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
  )
  target_sources(test_cli_ppl PRIVATE "${PROJECT_SOURCE_DIR}/src/cli/ppl_eval.cpp")
  seppia_add_test(cpu cli_validate_core tests/cpu/cli/validate_core.cpp seppia_core_host
                  seppia_gpu_host seppia_engine_host seppia_text nlohmann_json::nlohmann_json MT)
  target_sources(test_cli_validate_core PRIVATE "${PROJECT_SOURCE_DIR}/src/cli/validate_core.cpp")

  add_executable(bench_tokenizer tools/bench_tokenizer.cpp)
  target_include_directories(bench_tokenizer PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
  )
  target_link_libraries(bench_tokenizer PRIVATE seppia_text nlohmann_json::nlohmann_json)
  seppia_apply_warnings(bench_tokenizer)

  if(SEPPIA_ENABLE_CUDA)
    if(NOT WIN32)
      add_executable(vram_balloon tools/vram_balloon.cu)
      target_link_libraries(vram_balloon PRIVATE ${_seppia_cudart_target})
      seppia_apply_warnings(vram_balloon)
    endif()

    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
      find_path(SEPPIA_CUPTI_INCLUDE_DIR cupti.h
        HINTS ${CUDAToolkit_CUPTI_INCLUDE_DIR} ${CUDAToolkit_INCLUDE_DIRS}
              "${CUDAToolkit_ROOT}/include" "${CUDAToolkit_ROOT}/extras/CUPTI/include"
      )
      find_library(SEPPIA_CUPTI_LIBRARY cupti
        HINTS "${CUDAToolkit_LIBRARY_DIR}" "${CUDAToolkit_ROOT}/lib64"
              "${CUDAToolkit_ROOT}/extras/CUPTI/lib64"
      )
      if(SEPPIA_CUPTI_INCLUDE_DIR AND SEPPIA_CUPTI_LIBRARY)
        add_library(cupti_kernel_ledger SHARED tools/cupti_kernel_ledger.cpp)
        target_include_directories(cupti_kernel_ledger PRIVATE
          "${SEPPIA_CUPTI_INCLUDE_DIR}"
          ${CUDAToolkit_INCLUDE_DIRS}
        )
        target_link_libraries(cupti_kernel_ledger PRIVATE "${SEPPIA_CUPTI_LIBRARY}" Threads::Threads)
        set(_cupti_act_h "${SEPPIA_CUPTI_INCLUDE_DIR}/cupti_activity.h")
        if(EXISTS "${_cupti_act_h}")
          file(STRINGS "${_cupti_act_h}" _cupti_kernel_lines REGEX "\\}[ \t]*CUpti_ActivityKernel[0-9]+;")
          if(_cupti_kernel_lines)
            list(GET _cupti_kernel_lines -1 _cupti_kernel_last)
            if(_cupti_kernel_last MATCHES "(CUpti_ActivityKernel[0-9]+)")
              target_compile_definitions(cupti_kernel_ledger PRIVATE
                SEPPIA_CUPTI_KERNEL_RECORD=${CMAKE_MATCH_1}
              )
            endif()
          endif()
        endif()
        seppia_apply_warnings(cupti_kernel_ledger)
      elseif(SEPPIA_BUILD_CUPTI_LEDGER)
        message(FATAL_ERROR
          "SEPPIA_BUILD_CUPTI_LEDGER=ON requires CUPTI (cupti.h and libcupti) on Linux")
      endif()
    elseif(SEPPIA_BUILD_CUPTI_LEDGER)
      message(FATAL_ERROR "SEPPIA_BUILD_CUPTI_LEDGER=ON is only supported on Linux")
    endif()

    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
      add_executable(test_allocation_trace tests/formal/allocations.cpp tests/formal/trace.cpp)
      target_link_libraries(test_allocation_trace PRIVATE
                            seppia_test_support seppia_model_inkling2 seppia_gpu_cuda)
      seppia_apply_warnings(test_allocation_trace)
      foreach(symbol IN ITEMS dlsym mmap munmap ftruncate pwrite cudaMalloc cudaFree
              cudaHostAlloc cudaFreeHost cudaHostRegister cudaHostUnregister
              cudaHostGetDevicePointer cudaMemsetAsync cudaMemcpyAsync
              cudaStreamSynchronize cudaDeviceSynchronize)
        target_link_options(test_allocation_trace PRIVATE "LINKER:--wrap=${symbol}")
      endforeach()
      seppia_add_test(l0 allocation_parity
        COMMAND "${SEPPIA_PYTHON_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/scripts/check_allocation_trace.py"
                "$<TARGET_FILE:test_allocation_trace>"
        SANITIZER_LIFECYCLE TIMEOUT 120 DEPENDS test_allocation_trace)
    endif()

    seppia_add_test(l0 core_cuda_memory tests/cpu/core/cuda_memory.cpp seppia_core_cuda SANITIZER_LIFECYCLE)
    seppia_add_test(l0 core_load_plan_gpu tests/l0/core_load_plan.cpp seppia_core_cuda seppia_gpu_cuda SANITIZER_LIFECYCLE)
    seppia_add_test(l0 tier_auto_pin_note tests/cpu/tier/auto_pin_note.cpp seppia_tier_cuda SANITIZER_LIFECYCLE)
    seppia_add_test(l0 tier_disk_pinned tests/l0/tier_disk_pinned.cpp seppia_tier_cuda SANITIZER_LIFECYCLE)
    seppia_add_test(l0 tier_restore_stream_race tests/l0/tier_restore_stream_race.cpp seppia_tier_cuda SANITIZER_LIFECYCLE)
    seppia_add_test(l0 dma_stream_hazard_contract tests/l0/dma_stream_hazard_contract.cpp seppia_models_common seppia_gpu_cuda SANITIZER_KERNEL)
    target_sources(test_dma_stream_hazard_contract PRIVATE tests/l0/dma_stream_hazard_kernels.cu)
    seppia_add_test(l0 core_dma_batch tests/l0/core_dma_batch.cpp seppia_core_cuda seppia_kernels_blas seppia_gpu_cuda SANITIZER_KERNEL)
    seppia_add_test(l0 core_stream_graph_lifecycle tests/l0/core_stream_graph_lifecycle.cpp seppia_models_common seppia_gpu_cuda SANITIZER_LIFECYCLE)
    seppia_add_test(l0 models_expert_tier tests/l0/models_expert_tier.cpp seppia_models_common seppia_gpu_cuda SANITIZER_LIFECYCLE)
    seppia_add_test(l0 models_hybrid_qkv_prep tests/l0/models_hybrid_qkv_prep.cpp seppia_models_common seppia_gpu_cuda SANITIZER_KERNEL)
    seppia_add_test(l0 models_vision_streamer tests/l0/models_vision_streamer.cpp seppia_models_common seppia_kernels_blas seppia_gpu_cuda SANITIZER_LIFECYCLE)
    seppia_add_test(l0 models_spill_moe tests/l0/models_spill_moe.cpp seppia_models_common seppia_nn seppia_gpu_cuda SANITIZER_LIFECYCLE)
    seppia_add_test(l0 vmm_ram_park tests/l0/vmm_ram_park.cpp seppia_core_cuda SANITIZER_LIFECYCLE)
    seppia_add_test(l0 vmm_elastic_kv tests/l0/vmm_elastic_kv.cpp seppia_tier_cuda seppia_gpu_cuda SANITIZER_LIFECYCLE)
    seppia_add_test(l0 vmm_elastic_roundtrip tests/l0/vmm_elastic_roundtrip.cpp seppia_models_common seppia_model_inkling2 seppia_kernels_attn seppia_kernels_rope seppia_gpu_cuda SANITIZER_LIFECYCLE)
    seppia_add_test(l0 vmm_elastic_poison_kv tests/l0/vmm_elastic_poison_kv.cpp seppia_models_common seppia_gpu_cuda SANITIZER_LIFECYCLE)
    seppia_add_test(l0 vmm_reclaim_before_refusal tests/l0/vmm_reclaim_before_refusal.cpp seppia_models_common seppia_gpu_cuda SANITIZER_LIFECYCLE)
    seppia_add_test(l0 dspark_clear_caches tests/l0/dspark_clear_caches.cpp seppia_model_inkling2 seppia_models_common seppia_gpu_cuda SANITIZER_LIFECYCLE)
    seppia_add_test(l0 deepseek_clear_caches tests/l0/deepseek_clear_caches.cpp seppia_model_deepseek seppia_models_registry_host seppia_gpu_cuda nlohmann_json::nlohmann_json SANITIZER_LIFECYCLE)
    seppia_add_test(l0 batch_invariance tests/l0/batch_invariance.cpp seppia_nn seppia_lora seppia_kernels_dense seppia_kernels_attn seppia_gpu_cuda seppia_models_common_host SANITIZER_KERNEL)
    seppia_add_test(l0 qwen35_state_and_mtp_batch tests/l0/qwen35_state_and_mtp_batch.cpp seppia_model_qwen35 seppia_gpu_cuda seppia_models_common_host SANITIZER_LIFECYCLE)
    seppia_add_test(l0 draft_suffix_and_ckpt tests/l0/draft_suffix_and_ckpt.cpp seppia_models_common seppia_gpu_cuda SANITIZER_LIFECYCLE)
    seppia_add_test(l0 prefill_scratch_exactness tests/l0/prefill_scratch_exactness.cpp seppia_nn seppia_gpu_cuda SANITIZER_KERNEL)
    seppia_add_test(l0 nn_primitives tests/l0/nn_primitives.cpp seppia_models_common seppia_gpu_cuda SANITIZER_KERNEL)
    seppia_add_test(l0 models_lora_fold tests/l0/models_lora_fold.cpp seppia_lora seppia_gpu_cuda SANITIZER_KERNEL)
    seppia_add_test(l0 kernels_dense_gemv tests/l0/kernels_dense_gemv.cpp seppia_nn seppia_kernels_dense seppia_kernels_blas seppia_gpu_cuda seppia_models_common_host SANITIZER_KERNEL)
    seppia_add_test(l0 kernels_q8_tc_gemm tests/l0/kernels_q8_tc_gemm.cpp seppia_nn seppia_kernels_dense seppia_gpu_cuda seppia_models_common_host SANITIZER_KERNEL)
    seppia_add_test(l0 kernels_qwen4_sh9_and_hc tests/l0/kernels_qwen4_sh9_and_hc.cpp seppia_model_qwen4 seppia_nn seppia_kernels_dense seppia_kernels_moe seppia_gpu_cuda seppia_models_common_host SANITIZER_KERNEL)
    seppia_add_test(l0 kernels_qwen4_ple tests/l0/kernels_qwen4_ple.cpp seppia_model_qwen4 seppia_gpu_cuda seppia_models_common_host SANITIZER_KERNEL)
    seppia_add_test(l0 qwen4_mtp_batch tests/l0/qwen4_mtp_batch.cpp seppia_model_qwen4 seppia_gpu_cuda seppia_models_common_host SANITIZER_LIFECYCLE)
    seppia_add_test(l0 qwen4_q8_batch tests/l0/qwen4_q8_batch.cpp seppia_model_qwen4 seppia_gpu_cuda seppia_models_common_host SANITIZER_LIFECYCLE)
    seppia_add_test(l0 mtp_slot_pool tests/l0/mtp_slot_pool.cpp seppia_models_common seppia_gpu_cuda SANITIZER_LIFECYCLE)
    seppia_add_test(l0 kernels_fp8_a16_and_hc_cluster tests/l0/kernels_fp8_a16_and_hc_cluster.cpp seppia_model_qwen4 seppia_kernels_dense seppia_kernels_blas seppia_gpu_cuda seppia_models_common_host SANITIZER_KERNEL)
    seppia_add_test(l0 kernels_quant_matrix tests/l0/kernels_quant_matrix.cpp seppia_nn seppia_kernels_dense seppia_kernels_moe seppia_gpu_cuda seppia_models_common_host SANITIZER_KERNEL)
    seppia_add_test(l0 kernels_moe_experts tests/l0/kernels_moe_experts.cpp seppia_nn seppia_kernels_moe seppia_gpu_cuda seppia_models_common_host SANITIZER_KERNEL)
    if(SEPPIA_HAS_SM120A_ENABLED)
      add_library(test_nvfp4_mma_probe_120a OBJECT tests/l0/nvfp4_mma_probe_120a.cu)
      target_include_directories(test_nvfp4_mma_probe_120a PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_SOURCE_DIR}/src
      )
      seppia_configure_120a_target(test_nvfp4_mma_probe_120a)
      target_link_libraries(test_nvfp4_mma_probe_120a PRIVATE seppia_core_cuda)
      target_sources(test_kernels_moe_experts PRIVATE $<TARGET_OBJECTS:test_nvfp4_mma_probe_120a>)
    endif()
    seppia_add_test(l0 kernels_moe_lora tests/l0/kernels_moe_lora.cpp seppia_nn seppia_kernels_moe seppia_gpu_cuda SANITIZER_KERNEL)
    seppia_add_test(l0 kernels_fp8x tests/l0/kernels_fp8x.cu seppia_kernels_dense seppia_gpu_cuda SANITIZER_KERNEL)
    if(SEPPIA_HAS_SM120A_ENABLED)
      add_library(test_fp8x_probe_120a OBJECT tests/l0/fp8x_probe_120a.cu)
      target_include_directories(test_fp8x_probe_120a PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_SOURCE_DIR}/src
      )
      seppia_configure_120a_target(test_fp8x_probe_120a)
      target_link_libraries(test_fp8x_probe_120a PRIVATE seppia_core_cuda)
      target_sources(test_kernels_fp8x PRIVATE $<TARGET_OBJECTS:test_fp8x_probe_120a>)
    endif()
    seppia_add_test(l0 kernels_moe_cache tests/l0/kernels_moe_cache.cpp seppia_kernels_moe seppia_gpu_cuda SANITIZER_KERNEL)
    seppia_add_test(l0 kernels_attn_decode tests/l0/kernels_attn_decode.cpp seppia_kernels_attn seppia_gpu_cuda SANITIZER_KERNEL)
    seppia_add_test(l0 kernels_attn_lb tests/l0/kernels_attn_lb.cpp seppia_kernels_attn seppia_gpu_cuda SANITIZER_KERNEL)
    seppia_add_test(l0 kernels_attn_seal tests/l0/kernels_attn_seal.cpp seppia_kernels_attn seppia_gpu_cuda SANITIZER_KERNEL)
    target_sources(test_kernels_attn_seal PRIVATE tests/l0/seal_b2_l0.cu)
    seppia_add_test(l0 kernels_attn_prefill tests/l0/kernels_attn_prefill.cpp seppia_kernels_attn seppia_gpu_cuda SANITIZER_KERNEL)
    seppia_add_test(l0 kernels_gqa_qsa tests/l0/kernels_gqa_qsa.cpp seppia_kernels_attn seppia_gpu_cuda SANITIZER_KERNEL)
    seppia_add_test(l0 kernels_paged_attn tests/l0/kernels_paged_attn.cpp seppia_kernels_attn seppia_kernels_gdn seppia_gpu_cuda SANITIZER_KERNEL)
    seppia_add_test(l0 kernels_kv_resident tests/l0/kernels_kv_resident.cpp seppia_kernels_attn seppia_gpu_cuda SANITIZER_KERNEL)
    seppia_add_test(l0 models_kv_resident_wsl2 tests/l0/models_kv_resident_wsl2.cpp seppia_models_common seppia_gpu_cuda SANITIZER_LIFECYCLE ENVIRONMENT "SEPPIA_SIMULATE_WSL2=1")
    seppia_add_test(l0 kernels_head_sample tests/l0/kernels_head_sample.cpp seppia_models_common seppia_kernels_head seppia_gpu_cuda SANITIZER_KERNEL)
    seppia_add_test(l0 kernels_pruned_unembed tests/l0/kernels_pruned_unembed.cpp seppia_kernels_head seppia_kernels_dense seppia_gpu_cuda seppia_models_common_host SANITIZER_KERNEL)
    seppia_add_test(l0 kernels_pdl_graph tests/l0/kernels_pdl_graph.cpp seppia_kernels_norm seppia_kernels_dense seppia_kernels_moe seppia_kernels_gdn seppia_kernels_head seppia_gpu_cuda SANITIZER_KERNEL)
    seppia_add_test(l0 kernels_fuzz tests/l0/kernels_fuzz.cpp seppia_kernels_dense seppia_kernels_blas seppia_gpu_cuda seppia_models_common_host SANITIZER_KERNEL)
    seppia_add_test(l0 dflash2_kernels tests/l0/dflash2_kernels.cpp seppia_models_common seppia_gpu_cuda SANITIZER_KERNEL)
    seppia_add_test(l0 kernels_draft_block tests/l0/kernels_draft_block.cpp seppia_model_inkling2 seppia_gpu_cuda SANITIZER_KERNEL)
    seppia_add_test(l0 kernels_vision_vit tests/l0/kernels_vision_vit.cpp seppia_model_inkling2 seppia_gpu_cuda SANITIZER_KERNEL)
    seppia_add_test(l0 inkling2_wide_verify_oom tests/l0/inkling2_wide_verify_oom.cpp seppia_model_inkling2 seppia_gpu_cuda SANITIZER_LIFECYCLE)
    seppia_add_test(l0 kernels_qwen4_vision tests/l0/kernels_qwen4_vision.cpp seppia_model_qwen4 seppia_gpu_cuda SANITIZER_KERNEL)
    seppia_add_test(l0 qwen4_deferred_gdn_tree_and_slot_lifecycle tests/l0/qwen4_deferred_gdn_tree_and_slot_lifecycle.cpp seppia_kernels_gdn seppia_gpu_cuda SANITIZER_LIFECYCLE)
    seppia_add_test(l0 qwen4_step_graph_key_and_mapped_fallback tests/l0/qwen4_step_graph_key_and_mapped_fallback.cpp seppia_model_qwen4 seppia_gpu_cuda SANITIZER_LIFECYCLE)
    seppia_add_test(l0 qwen4_wide_seal tests/l0/qwen4_wide_seal.cpp seppia_model_qwen4 seppia_gpu_cuda SANITIZER_LIFECYCLE)
    seppia_add_test(l0 qsa_164k_int8_dflash2_ring tests/l0/qsa_164k_int8_dflash2_ring.cpp seppia_model_qwen4 seppia_models_common seppia_kernels_attn seppia_gpu_cuda SANITIZER_LIFECYCLE)
    seppia_add_test(l0 residency_and_graph_parity tests/l0/residency_and_graph_parity.cpp seppia_nn seppia_tier_cuda seppia_gpu_cuda SANITIZER_LIFECYCLE)
    seppia_add_test(l0 kernels_gdn tests/l0/kernels_gdn.cpp seppia_kernels_gdn seppia_gpu_cuda SANITIZER_KERNEL)
    seppia_add_test(l0 kernels_exl3 tests/l0/kernels_exl3.cpp seppia_kernels_dense seppia_kernels_moe seppia_model_qwen4 seppia_gpu_cuda SANITIZER_KERNEL)
    seppia_add_test(l0 kernels_moe_mxfp4 tests/l0/kernels_moe_mxfp4.cpp seppia_kernels_moe seppia_nn seppia_gpu_cuda SANITIZER_KERNEL)
    seppia_add_test(l0 kernels_moe_spill_ring tests/l0/kernels_moe_spill_ring.cpp seppia_kernels_moe seppia_nn seppia_gpu_cuda seppia_models_common_host SANITIZER_KERNEL)
    seppia_add_test(l0 kernels_moe_spill_parity tests/l0/kernels_moe_spill_parity.cpp seppia_models_common seppia_kernels_dense seppia_kernels_moe seppia_nn seppia_gpu_cuda SANITIZER_KERNEL)
    seppia_add_test(l0 kernels_moe_iq_dp4a tests/l0/kernels_moe_iq_dp4a.cpp seppia_kernels_moe seppia_nn seppia_gpu_cuda seppia_models_common_host SANITIZER_KERNEL)
    seppia_add_test(l0 kernels_dense_router_fused tests/l0/kernels_dense_router_fused.cpp seppia_kernels_dense seppia_kernels_moe seppia_gpu_cuda SANITIZER_KERNEL)
    seppia_add_test(l0 kernels_q8_fusion_and_pruned tests/l0/kernels_q8_fusion_and_pruned.cpp seppia_kernels_blas seppia_kernels_dense seppia_kernels_head seppia_kernels_norm seppia_nn seppia_gpu_cuda SANITIZER_KERNEL)
    seppia_add_test(l0 kernels_mhc tests/l0/kernels_mhc.cpp seppia_kernels_norm seppia_gpu_cuda SANITIZER_KERNEL)
    seppia_add_test(l0 kernels_mla_dual_branch tests/l0/kernels_mla_dual_branch.cpp seppia_kernels_attn seppia_kernels_rope seppia_kernels_dense seppia_nn seppia_gpu_cuda SANITIZER_KERNEL)
    seppia_add_test(l0 kernels_numerical_stress tests/l0/kernels_numerical_stress.cpp seppia_kernels_attn seppia_kernels_rope seppia_kernels_gdn seppia_kernels_dense seppia_kernels_norm seppia_model_qwen4 seppia_models_common seppia_gpu_cuda SANITIZER_KERNEL)
    seppia_add_test(l0 kernels_mla_paged tests/l0/kernels_mla_paged.cpp seppia_model_deepseek seppia_models_common seppia_kernels_attn seppia_kernels_rope seppia_kernels_dense seppia_nn seppia_models_registry_host seppia_gpu_cuda nlohmann_json::nlohmann_json SANITIZER_KERNEL)
    seppia_add_test(l0 kernels_deepseek_engram_vision tests/l0/kernels_deepseek_engram_vision.cpp seppia_model_deepseek seppia_kernels_moe seppia_gpu_cuda SANITIZER_KERNEL)
    seppia_add_test(l0 kernels_deepseek_dspark tests/l0/kernels_deepseek_dspark.cpp seppia_model_deepseek seppia_kernels_head seppia_gpu_cuda SANITIZER_KERNEL)
    seppia_add_test(l0 kernels_nemochonk_gdp tests/l0/kernels_nemochonk_gdp.cpp seppia_model_nemochonk seppia_kernels_attn seppia_kernels_head seppia_gpu_cuda SANITIZER_KERNEL)
    seppia_add_test(l0 kernels_nemochonk_vision tests/l0/kernels_nemochonk_vision.cpp seppia_model_nemochonk seppia_gpu_cuda SANITIZER_KERNEL)
    seppia_add_test(l0 kernels_nemochonk_vit_fa tests/l0/kernels_nemochonk_vit_fa.cpp seppia_model_nemochonk seppia_gpu_cuda SANITIZER_KERNEL)
    seppia_add_test(l0 nemochonk_step_graph_and_mtp_rollback tests/l0/nemochonk_step_graph_and_mtp_rollback.cpp seppia_model_nemochonk seppia_gpu_cuda SANITIZER_LIFECYCLE)
    seppia_add_test(l0 kernels_muse_glimmer tests/l0/kernels_muse_glimmer.cpp seppia_model_muse_glimmer seppia_kernels_norm seppia_kernels_head seppia_gpu_cuda SANITIZER_KERNEL)
    seppia_add_test(l0 kernels_muse_glimmer_vision tests/l0/kernels_muse_glimmer_vision.cpp seppia_model_muse_glimmer seppia_gpu_cuda nlohmann_json::nlohmann_json SANITIZER_KERNEL)
    seppia_add_test(l0 muse_glimmer_step_graph_and_swa_lifecycle tests/l0/muse_glimmer_step_graph_and_swa_lifecycle.cpp seppia_model_muse_glimmer seppia_gpu_cuda nlohmann_json::nlohmann_json SANITIZER_LIFECYCLE)
    seppia_add_test(l0 model_runtime_warm_batch_contract tests/l0/model_runtime_warm_batch_contract.cpp ${seppia_family_runtimes} seppia_models_registry_host seppia_gpu_cuda nlohmann_json::nlohmann_json SANITIZER_LIFECYCLE)
    seppia_add_test(l0 kv_all12_matrix tests/l0/kv_all12_matrix.cpp seppia_kernels_attn seppia_gpu_cuda SANITIZER_KERNEL)
    seppia_add_test(l0 quant_all_loaders tests/l0/quant_all_loaders.cpp seppia_nn seppia_kernels_dense seppia_kernels_moe seppia_gpu_cuda seppia_models_common SANITIZER_KERNEL)
    seppia_add_test(l0 quant_kernel_contract tests/l0/quant_kernel_contract.cpp seppia_nn seppia_kernels_dense seppia_kernels_moe seppia_kernels_attn seppia_kernels_rope seppia_kernels_gdn seppia_kernels_norm seppia_gpu_cuda seppia_models_common_host SANITIZER_KERNEL)
    seppia_add_test(l0 lora_quant_and_steering tests/l0/lora_quant_and_steering.cpp seppia_lora seppia_edit seppia_nn seppia_kernels_dense seppia_model_deepseek seppia_gpu_cuda seppia_models_common_host SANITIZER_KERNEL)

    seppia_static_library(seppia_test_family_laws
      tests/common/family_laws.cpp
    )
    target_include_directories(seppia_test_family_laws PRIVATE
      "${PROJECT_SOURCE_DIR}/tests/common"
    )
    target_link_libraries(seppia_test_family_laws PUBLIC
      seppia_test_family_laws_host
      seppia_test_synthetic
      seppia_engine_cuda
      seppia_gpu_cuda
      seppia_text
      nlohmann_json::nlohmann_json
    )

    seppia_add_test(l0 family_contract tests/l0/family_contract.cpp
                    seppia_test_family_laws seppia_test_synthetic seppia_engine_cuda
                    SANITIZER_LIFECYCLE)

    seppia_add_test(l1 real_weight_contract tests/l1/real_weight_contract.cpp
                    seppia_test_family_laws seppia_test_synthetic seppia_engine_cuda)
    seppia_add_test(l1 model_contract tests/l1/model_contract.cpp seppia_engine_cuda)
    seppia_add_test(l1 model_contract_deepseek tests/l1/model_contract_deepseek.cpp seppia_engine_cuda nlohmann_json::nlohmann_json)
    seppia_add_test(l1 model_contract_nemochonk tests/l1/model_contract_nemochonk.cpp seppia_engine_cuda nlohmann_json::nlohmann_json)
    seppia_add_test(l1 model_contract_muse_glimmer tests/l1/model_contract_muse_glimmer.cpp seppia_engine_cuda nlohmann_json::nlohmann_json)
    seppia_add_test(l1 model_layer tests/l1/model_layer.cpp seppia_engine_cuda)
    seppia_add_test(l1 model_reuse tests/l1/model_reuse.cpp seppia_engine_cuda)
    seppia_add_test(l1 model_decode_graph tests/l1/model_decode_graph.cpp seppia_engine_cuda)
    seppia_add_test(l1 model_prefill tests/l1/model_prefill.cpp seppia_engine_cuda)
    seppia_add_test(l1 model_prefill_batch tests/l1/model_prefill_batch.cpp seppia_engine_cuda)
    seppia_add_test(l1 model_drafter tests/l1/model_drafter.cpp seppia_engine_cuda)
    seppia_add_test(l1 model_vision tests/l1/model_vision.cpp seppia_engine_cuda seppia_image)
    seppia_add_test(l1 model_router_hotswap tests/l1/model_router_hotswap.cpp seppia_serve seppia_engine_cuda)
    seppia_add_test(l1 serve_admin_gpu tests/l1/serve_admin_gpu.cpp seppia_serve seppia_engine_cuda httplib::httplib nlohmann_json::nlohmann_json)
  endif()
endif()
