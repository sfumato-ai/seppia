# GPU auto-detection for single-architecture "native" builds.
#
# Included from CMakeLists.txt when SEPPIA_ENABLE_LEGACY_ARCH=OFF. Every
# failure mode is fail-safe: an empty result from
# seppia_detect_native_gpu_arch() means "keep the default CUDA architectures"
# and never breaks configuration.
#
# Optional inputs:
#   SEPPIA_NVIDIA_SMI  Path to the nvidia-smi binary (auto-detected when
#                      unset; point it anywhere to override detection).
#   SEPPIA_GPU_INDEX   Zero-based GPU index to target on multi-GPU hosts
#                      (default: the first GPU reported by nvidia-smi).

set(SEPPIA_GPU_INDEX "" CACHE STRING
    "GPU index to build for when SEPPIA_ENABLE_LEGACY_ARCH=OFF (default: first GPU)")

function(seppia_map_compute_cap cap out_var)
  set(_arch "")
  if(cap MATCHES "^([0-9]+)\\.([0-9]+)$")
    set(_major "${CMAKE_MATCH_1}")
    set(_minor "${CMAKE_MATCH_2}")
    if("${_major}.${_minor}" STREQUAL "12.0")
      set(_arch "120a")
    elseif("${_major}.${_minor}" STREQUAL "12.1")
      set(_arch "121a")
    elseif("${_major}.${_minor}" STREQUAL "8.9")
      set(_arch "89")
    elseif("${_major}.${_minor}" STREQUAL "8.6")
      set(_arch "86")
    elseif("${_major}.${_minor}" STREQUAL "8.0")
      set(_arch "80")
    elseif(_minor LESS 10)
      math(EXPR _num "${_major} * 10 + ${_minor}")
      if(_num GREATER_EQUAL 80)
        set(_arch "${_num}")
      endif()
    endif()
  endif()
  set(${out_var} "${_arch}" PARENT_SCOPE)
endfunction()

function(seppia_detect_native_gpu_arch out_var)
  set(${out_var} "" PARENT_SCOPE)
  if(NOT SEPPIA_NVIDIA_SMI)
    find_program(SEPPIA_NVIDIA_SMI NAMES nvidia-smi)
  endif()
  if(NOT SEPPIA_NVIDIA_SMI)
    message(WARNING
      "seppia: nvidia-smi not found; keeping the default CUDA architectures "
      "(set SEPPIA_TARGET_ARCH or SEPPIA_NVIDIA_SMI to override)")
    return()
  endif()
  execute_process(
    COMMAND "${SEPPIA_NVIDIA_SMI}" --query-gpu=index,compute_cap --format=csv,noheader
    OUTPUT_VARIABLE _seppia_caps
    RESULT_VARIABLE _seppia_rc
    ERROR_QUIET
    OUTPUT_STRIP_TRAILING_WHITESPACE
    TIMEOUT 10)
  if(NOT _seppia_rc EQUAL 0)
    message(WARNING
      "seppia: nvidia-smi query failed (exit ${_seppia_rc}); keeping the default CUDA architectures")
    return()
  endif()
  string(REPLACE "\n" ";" _seppia_lines "${_seppia_caps}")
  set(_seppia_gpu_indices)
  set(_seppia_gpu_archs)
  set(_seppia_pos 0)
  foreach(_line IN LISTS _seppia_lines)
    string(STRIP "${_line}" _line)
    if(_line STREQUAL "")
      continue()
    endif()
    string(REPLACE "," ";" _parts "${_line}")
    list(LENGTH _parts _nparts)
    if(_nparts GREATER_EQUAL 2)
      list(GET _parts 0 _gpu_index)
      list(GET _parts 1 _cap)
    else()
      set(_gpu_index "${_seppia_pos}")
      set(_cap "${_line}")
    endif()
    string(STRIP "${_gpu_index}" _gpu_index)
    string(STRIP "${_cap}" _cap)
    seppia_map_compute_cap("${_cap}" _arch)
    if(_arch STREQUAL "")
      message(WARNING
        "seppia: GPU ${_gpu_index} reports unsupported compute capability '${_cap}' (< sm_80); ignoring it")
      math(EXPR _seppia_pos "${_seppia_pos} + 1")
      continue()
    endif()
    list(APPEND _seppia_gpu_indices "${_gpu_index}")
    list(APPEND _seppia_gpu_archs "${_arch}")
    math(EXPR _seppia_pos "${_seppia_pos} + 1")
  endforeach()
  if(NOT _seppia_gpu_archs)
    message(WARNING "seppia: no supported GPU reported; keeping the default CUDA architectures")
    return()
  endif()
  set(_seppia_selected 0)
  if(NOT SEPPIA_GPU_INDEX STREQUAL "")
    if(SEPPIA_GPU_INDEX MATCHES "^[0-9]+$")
      list(FIND _seppia_gpu_indices "${SEPPIA_GPU_INDEX}" _seppia_sel_pos)
      if(_seppia_sel_pos GREATER_EQUAL 0)
        set(_seppia_selected ${_seppia_sel_pos})
      else()
        message(WARNING
          "seppia: SEPPIA_GPU_INDEX=${SEPPIA_GPU_INDEX} does not match any reported GPU; using the first GPU")
      endif()
    else()
      message(WARNING "seppia: ignoring non-numeric SEPPIA_GPU_INDEX='${SEPPIA_GPU_INDEX}'")
    endif()
  endif()
  list(GET _seppia_gpu_indices ${_seppia_selected} _seppia_sel_index)
  list(GET _seppia_gpu_archs ${_seppia_selected} _seppia_sel_arch)
  message(STATUS "seppia: detected GPU ${_seppia_sel_index} -> CUDA architecture ${_seppia_sel_arch}")
  set(${out_var} "${_seppia_sel_arch}" PARENT_SCOPE)
endfunction()

function(seppia_native_build_summary)
  message(STATUS "seppia: CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
  if(SEPPIA_HOST_NATIVE_FLAGS)
    string(REPLACE ";" " " _seppia_native_flags "${SEPPIA_HOST_NATIVE_FLAGS}")
    message(STATUS "seppia: host-native flags: ${_seppia_native_flags}")
  else()
    message(STATUS "seppia: host-native flags: none")
  endif()
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND EXISTS "/proc/meminfo")
    file(STRINGS "/proc/meminfo" _seppia_meminfo REGEX "^MemAvailable:")
    if(_seppia_meminfo)
      string(REGEX REPLACE "^MemAvailable:[ \t]+([0-9]+) kB.*" "\\1" _seppia_avail_kb "${_seppia_meminfo}")
      if(_seppia_avail_kb MATCHES "^[0-9]+$")
        math(EXPR _seppia_avail_gib "${_seppia_avail_kb} / 1048576")
        math(EXPR _seppia_jobs "${_seppia_avail_gib} / 2")
        cmake_host_system_information(RESULT _seppia_cores QUERY NUMBER_OF_LOGICAL_CORES)
        if(_seppia_jobs GREATER _seppia_cores)
          set(_seppia_jobs "${_seppia_cores}")
        endif()
        if(_seppia_jobs LESS 1)
          set(_seppia_jobs 1)
        endif()
        message(STATUS
          "seppia: build parallelism hint: -j${_seppia_jobs} (~2 GiB RAM per nvcc job, ${_seppia_avail_gib} GiB available)")
        if(_seppia_avail_gib LESS 4)
          message(WARNING
            "seppia: only ${_seppia_avail_gib} GiB RAM available; builds may thrash swap or OOM - use -j1 or free memory first")
        endif()
      endif()
    endif()
  endif()
endfunction()