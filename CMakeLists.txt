# Auto-generated from CUDAXceed v1.2.3 SSOT via scripts/export_fork.py (amperexceed-dense)
cmake_minimum_required(VERSION 3.24)
project(AmpereXceedDense VERSION 1.2.3 LANGUAGES CXX)
include(GNUInstallDirs)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Resolve real git SHA (overridable via -DVX_GIT_SHA=<sha> for release builds).
if(EXISTS "${CMAKE_SOURCE_DIR}/.git/HEAD")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/.git/HEAD")
  file(READ "${CMAKE_SOURCE_DIR}/.git/HEAD" _XCEED_GIT_HEAD_RAW)
  string(STRIP "${_XCEED_GIT_HEAD_RAW}" _XCEED_GIT_HEAD_STR)
  if(_XCEED_GIT_HEAD_STR MATCHES "^ref: (.+)$")
    if(EXISTS "${CMAKE_SOURCE_DIR}/.git/${CMAKE_MATCH_1}")
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/.git/${CMAKE_MATCH_1}")
    endif()
    if(EXISTS "${CMAKE_SOURCE_DIR}/.git/packed-refs")
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/.git/packed-refs")
    endif()
  endif()
endif()
if(NOT VX_GIT_SHA OR VX_GIT_SHA STREQUAL "unknown")
  execute_process(
    COMMAND git describe --always --dirty --abbrev=12
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    OUTPUT_VARIABLE VX_GIT_SHA
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
  )
endif()
if(NOT VX_GIT_SHA)
  set(VX_GIT_SHA "unknown")
endif()

# Host compiler lower-bound checks (C++20 <format>).
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 13)
    message(FATAL_ERROR "AmpereXceed-Dense needs GCC >= 13 for C++20 <format> (found ${CMAKE_CXX_COMPILER_VERSION})")
  endif()
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 17)
    message(FATAL_ERROR "AmpereXceed-Dense needs Clang >= 17 for C++20 <format> (found ${CMAKE_CXX_COMPILER_VERSION})")
  endif()
elseif(MSVC)
  if(MSVC_VERSION LESS 1930)
    message(FATAL_ERROR "AmpereXceed-Dense needs MSVC >= 1930 (Visual Studio 2022+) for C++20 <format> (found ${MSVC_VERSION})")
  endif()
else()
  message(FATAL_ERROR "AmpereXceed-Dense supports GCC, Clang and MSVC only (found ${CMAKE_CXX_COMPILER_ID})")
endif()

# Accept unified VX_* / CX_* aliases as defaults without letting stale cached aliases
# silently override an explicit -DAXD_CUDA / -DAXD_WERROR / -DAXD_PTXAS_AUDIT / -DAXD_NATIVE_ARCH.
set(_XCEED_DEFAULT_CUDA ON)
if(DEFINED VX_CUDA)
  set(_XCEED_DEFAULT_CUDA "${VX_CUDA}")
elseif(DEFINED CX_CUDA)
  set(_XCEED_DEFAULT_CUDA "${CX_CUDA}")
endif()
set(_XCEED_DEFAULT_WERROR OFF)
if(DEFINED VX_WERROR)
  set(_XCEED_DEFAULT_WERROR "${VX_WERROR}")
elseif(DEFINED CX_WERROR)
  set(_XCEED_DEFAULT_WERROR "${CX_WERROR}")
endif()
set(_XCEED_DEFAULT_PTXAS_AUDIT OFF)
if(DEFINED VX_PTXAS_AUDIT)
  set(_XCEED_DEFAULT_PTXAS_AUDIT "${VX_PTXAS_AUDIT}")
elseif(DEFINED CX_PTXAS_AUDIT)
  set(_XCEED_DEFAULT_PTXAS_AUDIT "${CX_PTXAS_AUDIT}")
endif()
set(_XCEED_DEFAULT_NATIVE_ARCH OFF)
if(DEFINED VX_NATIVE_ARCH)
  set(_XCEED_DEFAULT_NATIVE_ARCH "${VX_NATIVE_ARCH}")
elseif(DEFINED CX_NATIVE_ARCH)
  set(_XCEED_DEFAULT_NATIVE_ARCH "${CX_NATIVE_ARCH}")
endif()
set(_XCEED_DEFAULT_ALLOW_UNSUP OFF)
if(DEFINED VX_ALLOW_UNSUPPORTED_COMPILER)
  set(_XCEED_DEFAULT_ALLOW_UNSUP "${VX_ALLOW_UNSUPPORTED_COMPILER}")
endif()

option(AXD_CUDA "Enable CUDA GPU execution (Ampere sm_86/sm_80 (RTX 30xx / A100) Universal Dense/VLM Engine)" "${_XCEED_DEFAULT_CUDA}")
option(AXD_WERROR "Treat compiler warnings as errors" "${_XCEED_DEFAULT_WERROR}")
option(AXD_PTXAS_AUDIT "Emit verbose ptxas register/spill telemetry (-Xptxas=-v)" "${_XCEED_DEFAULT_PTXAS_AUDIT}")
option(AXD_NATIVE_ARCH "Compile CUDA kernels only for the locally detected GPU (fast developer build)" "${_XCEED_DEFAULT_NATIVE_ARCH}")
option(AXD_ALLOW_UNSUPPORTED_COMPILER "Downgrade CUDA host compiler ceiling checks to warnings" "${_XCEED_DEFAULT_ALLOW_UNSUP}")
if(AXD_ALLOW_UNSUPPORTED_COMPILER)
  set(_XCEED_COMP_CHECK_LEVEL WARNING)
else()
  set(_XCEED_COMP_CHECK_LEVEL FATAL_ERROR)
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(_XCEED_IS_X86 FALSE)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86)$")
  set(_XCEED_IS_X86 TRUE)
endif()
set(_XCEED_IS_ARM64 FALSE)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
  set(_XCEED_IS_ARM64 TRUE)
endif()

if(MSVC)
  if(_XCEED_IS_X86)
    add_compile_options(
      "$<$<COMPILE_LANGUAGE:CXX>:/W4;/permissive-;/utf-8;/Zc:__cplusplus;/EHsc;/bigobj;/arch:AVX2;/wd4100;/wd4189;/wd4244;/wd4267;/wd4324;/wd4456;/wd4458>"
      "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/Zc:__cplusplus,/EHsc,/permissive-,/bigobj,/arch:AVX2,/wd4100,/wd4189,/wd4244,/wd4267,/wd4324,/wd4456,/wd4458>"
    )
  else()
    add_compile_options(
      "$<$<COMPILE_LANGUAGE:CXX>:/W4;/permissive-;/utf-8;/Zc:__cplusplus;/EHsc;/bigobj;/wd4100;/wd4189;/wd4244;/wd4267;/wd4324;/wd4456;/wd4458>"
      "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/Zc:__cplusplus,/EHsc,/permissive-,/bigobj,/wd4100,/wd4189,/wd4244,/wd4267,/wd4324,/wd4456,/wd4458>"
    )
  endif()
  if(AXD_WERROR)
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/WX>")
  endif()
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
else()
  if(_XCEED_IS_X86)
    add_compile_options(
      "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wno-unused-parameter;-mavx2;-mfma;-mf16c;-ffp-contract=off>"
      "$<$<COMPILE_LANGUAGE:CUDA>:-Wno-deprecated-gpu-targets;-Xcompiler=-mavx2,-mfma,-mf16c,-ffp-contract=off>"
    )
  else()
    add_compile_options(
      "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wno-unused-parameter;-ffp-contract=off>"
      "$<$<COMPILE_LANGUAGE:CUDA>:-Wno-deprecated-gpu-targets;-Xcompiler=-ffp-contract=off>"
    )
  endif()
  if(AXD_WERROR)
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-Werror>")
  endif()
endif()

if(AXD_CUDA)
  if(WIN32 AND NOT DEFINED CUDAToolkit_ROOT AND "$ENV{CUDA_PATH}" STREQUAL "")
    set(_XCEED_WIN_PF "$ENV{ProgramFiles}")
    if(NOT _XCEED_WIN_PF)
      set(_XCEED_WIN_PF "C:/Program Files")
    endif()
    foreach(_cuda_cand "v12.9" "v12.8")
      if(EXISTS "${_XCEED_WIN_PF}/NVIDIA GPU Computing Toolkit/CUDA/${_cuda_cand}/bin/nvcc.exe")
        set(CUDAToolkit_ROOT "${_XCEED_WIN_PF}/NVIDIA GPU Computing Toolkit/CUDA/${_cuda_cand}")
        break()
      endif()
    endforeach()
  endif()
  find_package(CUDAToolkit REQUIRED)
  set(_XCEED_NATIVE_SM "86-real;80-real")
  if(AXD_NATIVE_ARCH)
    execute_process(
      COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
      RESULT_VARIABLE _xceed_nvsmi_rc
      OUTPUT_VARIABLE _xceed_nvsmi_out
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
    )
    if(_xceed_nvsmi_rc EQUAL 0 AND _xceed_nvsmi_out MATCHES "([0-9]+)\.([0-9]+)")
      set(_xceed_cc "${CMAKE_MATCH_1}${CMAKE_MATCH_2}")
      if(_xceed_cc STREQUAL "90" OR _xceed_cc STREQUAL "100" OR _xceed_cc STREQUAL "103" OR _xceed_cc STREQUAL "120" OR _xceed_cc STREQUAL "121")
        set(_XCEED_NATIVE_SM "${_xceed_cc}a-real")
      else()
        set(_XCEED_NATIVE_SM "${_xceed_cc}-real")
      endif()
      message(STATUS "AmpereXceed-Dense: AXD_NATIVE_ARCH=ON detected local GPU -> ${_XCEED_NATIVE_SM}")
    else()
      message(WARNING "AmpereXceed-Dense: AXD_NATIVE_ARCH=ON could not query nvidia-smi; falling back to 86-real;80-real")
    endif()
  endif()
  if(NOT DEFINED AXD_CUDA_ARCH)
    if(AXD_NATIVE_ARCH)
      set(AXD_CUDA_ARCH "${_XCEED_NATIVE_SM}")
    elseif(DEFINED VX_CUDA_ARCH)
      set(AXD_CUDA_ARCH "${VX_CUDA_ARCH}")
    elseif(DEFINED CX_CUDA_ARCH)
      set(AXD_CUDA_ARCH "${CX_CUDA_ARCH}")
    elseif(DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "" AND NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "52")
      set(AXD_CUDA_ARCH "${CMAKE_CUDA_ARCHITECTURES}")
    else()
      set(AXD_CUDA_ARCH "86-real;80-real")
    endif()
  endif()
  if(AXD_CUDA_ARCH MATCHES "(^|;)[0-9]+a(-|;|$)" AND CMAKE_VERSION VERSION_LESS "3.26")
    message(FATAL_ERROR "AmpereXceed-Dense: CUDA architecture 'a' targets (${AXD_CUDA_ARCH}) require CMake >= 3.26 (found ${CMAKE_VERSION}).")
  endif()
  set(CMAKE_CUDA_ARCHITECTURES "${AXD_CUDA_ARCH}")
  set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
  if(UNIX AND NOT CMAKE_CUDA_HOST_COMPILER AND "$ENV{CUDAHOSTCXX}" STREQUAL "" AND CMAKE_CXX_COMPILER)
    set(CMAKE_CUDA_HOST_COMPILER "${CMAKE_CXX_COMPILER}" CACHE FILEPATH "CUDA host compiler" FORCE)
  endif()
  if(MSVC)
    if(NOT DEFINED CMAKE_MSVC_RUNTIME_LIBRARY)
      set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
    endif()
    add_link_options(
      "$<$<CONFIG:Debug>:/NODEFAULTLIB:LIBCMTD>"
      "$<$<NOT:$<CONFIG:Debug>>:/NODEFAULTLIB:LIBCMT>"
    )
  endif()
  enable_language(CUDA)
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS "12.8")
    message(FATAL_ERROR "AmpereXceed-Dense requires CUDA >= 12.8 (found nvcc ${CMAKE_CUDA_COMPILER_VERSION})")
  endif()
  set(_XCEED_CUDA12_HINT "Pass -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=g++-14 (Linux) or -T v143 (VS 2022)")
  set(_XCEED_CUDA13_HINT "Pass -DCMAKE_CXX_COMPILER=g++-15 -DCMAKE_CUDA_HOST_COMPILER=g++-15 (Linux) or -T v143 (VS 2022)")
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS "13.0")
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 15)
      message(${_XCEED_COMP_CHECK_LEVEL} "CUDA ${CMAKE_CUDA_COMPILER_VERSION} needs GCC 13-14 (found ${CMAKE_CXX_COMPILER_VERSION}). ${_XCEED_CUDA12_HINT}, or pass -DAXD_ALLOW_UNSUPPORTED_COMPILER=ON.")
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 20)
      message(${_XCEED_COMP_CHECK_LEVEL} "CUDA ${CMAKE_CUDA_COMPILER_VERSION} needs Clang 17-19 (found ${CMAKE_CXX_COMPILER_VERSION}). ${_XCEED_CUDA12_HINT}, or pass -DAXD_ALLOW_UNSUPPORTED_COMPILER=ON.")
    elseif(MSVC AND MSVC_VERSION GREATER 1944)
      message(${_XCEED_COMP_CHECK_LEVEL} "CUDA ${CMAKE_CUDA_COMPILER_VERSION} needs MSVC of VS 2022 (_MSC_VER 1930-1944, found ${MSVC_VERSION}). ${_XCEED_CUDA12_HINT}, or pass -DAXD_ALLOW_UNSUPPORTED_COMPILER=ON.")
    endif()
  elseif(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS "13.2")
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 16)
      message(${_XCEED_COMP_CHECK_LEVEL} "CUDA ${CMAKE_CUDA_COMPILER_VERSION} supports GCC 13-15 (found ${CMAKE_CXX_COMPILER_VERSION}). ${_XCEED_CUDA13_HINT}, or pass -DAXD_ALLOW_UNSUPPORTED_COMPILER=ON.")
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 21)
      message(${_XCEED_COMP_CHECK_LEVEL} "CUDA ${CMAKE_CUDA_COMPILER_VERSION} supports Clang 17-20 (found ${CMAKE_CXX_COMPILER_VERSION}). ${_XCEED_CUDA13_HINT}, or pass -DAXD_ALLOW_UNSUPPORTED_COMPILER=ON.")
    elseif(MSVC AND MSVC_VERSION GREATER 1944)
      message(${_XCEED_COMP_CHECK_LEVEL} "CUDA ${CMAKE_CUDA_COMPILER_VERSION} supports MSVC of VS 2022 (_MSC_VER 1930-1944, found ${MSVC_VERSION}). ${_XCEED_CUDA13_HINT}, or pass -DAXD_ALLOW_UNSUPPORTED_COMPILER=ON.")
    endif()
  endif()
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_EXTENSIONS OFF)
  if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
    add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:--threads=0;--split-compile=8;-Xptxas=--split-compile=8>")
  endif()
  option(AXD_CUDA_FATBIN_COMPRESS "Compress embedded CUDA fatbinaries (--compress-mode=size on CUDA 12.9+, -Xfatbin=-compress-all on older)" ON)
  if(AXD_CUDA_FATBIN_COMPRESS)
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.9")
      string(APPEND CMAKE_CUDA_FLAGS " --compress-mode=size")
    else()
      string(APPEND CMAKE_CUDA_FLAGS " -Xfatbin=-compress-all")
    endif()
  endif()
  if(AXD_PTXAS_AUDIT)
    add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>")
  endif()
  if(UNIX AND EXISTS "${CUDAToolkit_LIBRARY_DIR}/libcudart_static.a")
    get_target_property(_xceed_cudart_loc CUDA::cudart_static IMPORTED_LOCATION)
    if(_xceed_cudart_loc AND EXISTS "${_xceed_cudart_loc}")
      file(REAL_PATH "${_xceed_cudart_loc}" _xceed_cudart_real)
      file(REAL_PATH "${CUDAToolkit_LIBRARY_DIR}/libcudart_static.a" _xceed_tk_cudart_real)
      if(NOT "${_xceed_cudart_real}" STREQUAL "${_xceed_tk_cudart_real}")
        set_target_properties(CUDA::cudart_static PROPERTIES IMPORTED_LOCATION "${_xceed_tk_cudart_real}")
      endif()
    endif()
  endif()
  if(CMAKE_CUDA_COMPILER_VERSION MATCHES "^([0-9]+)\.([0-9]+)")
    set(_XCEED_CUDA_MAJ "${CMAKE_MATCH_1}")
    set(_XCEED_CUDA_MIN "${CMAKE_MATCH_2}")
  else()
    set(_XCEED_CUDA_MAJ "${CUDAToolkit_VERSION_MAJOR}")
    set(_XCEED_CUDA_MIN "${CUDAToolkit_VERSION_MINOR}")
  endif()
  list(JOIN AXD_CUDA_ARCH "," _XCEED_ARCH_CSV)
  add_compile_definitions(
    VX_CUDA_VERSION_MAJOR=${_XCEED_CUDA_MAJ}
    VX_CUDA_VERSION_MINOR=${_XCEED_CUDA_MIN}
    VX_COMPILED_CUDA_ARCHS="${_XCEED_ARCH_CSV}"
  )
  set_source_files_properties(
    src/probe/probe_cuda.cu
    PROPERTIES COMPILE_DEFINITIONS
      "VX_VERSION_STR=\"${PROJECT_VERSION}\";CX_VERSION_STR=\"${PROJECT_VERSION}\";VX_GIT_SHA=\"${VX_GIT_SHA}\";CX_BRAND_NAME=\"AmpereXceed-Dense\";CX_BRAND_SLUG=\"amperexceed-dense\""
  )
  message(STATUS "AmpereXceed-Dense v${PROJECT_VERSION} CUDA ${CUDAToolkit_VERSION} architectures: ${CMAKE_CUDA_ARCHITECTURES}")
else()
  add_compile_definitions(VX_COMPILED_CUDA_ARCHS="none")
endif()

set(_XCEED_BUILD_ID "${VX_GIT_SHA}-amperexceed-dense")
set_source_files_properties(
  src/platform/platform_common.cpp
  PROPERTIES COMPILE_DEFINITIONS "VX_BUILD_ID=\"${_XCEED_BUILD_ID}\""
)
set_source_files_properties(
  src/cli/vx_dense_only_main.cpp
  src/cli/axd_main.cpp
  src/cli/bundle_hub.cpp
  src/plan/dense_planner.cpp
  src/probe/probe_host.cpp
  src/server/protocol_adapters.cpp
  src/server/openai_server.cpp
  PROPERTIES COMPILE_DEFINITIONS
    "VX_VERSION_STR=\"${PROJECT_VERSION}\";CX_VERSION_STR=\"${PROJECT_VERSION}\";VX_GIT_SHA=\"${VX_GIT_SHA}\";CX_BRAND_NAME=\"AmpereXceed-Dense\";CX_BRAND_SLUG=\"amperexceed-dense\";CX_DENSE_CLI_NAME=\"axd\""
)

add_library(axdhost STATIC
  src/arch/arch_pack_dense_stub.cpp
  src/platform/platform_common.cpp
  src/platform/platform_linux.cpp
  src/platform/platform_windows.cpp
  src/core/ggml_types.cpp
  src/core/json.cpp
  src/core/sha256.cpp
  src/gguf/gguf.cpp
  src/gguf/gguf_writer.cpp
  src/fitq/fitq_file.cpp
  src/fitq/fitq2_file.cpp
  src/fitq/fitq_dense_model.cpp
  src/probe/probe_host.cpp
  src/quant/dequant.cpp
  src/tokenizer/tokenizer.cpp
  src/model/dense_model.cpp
  src/model/engram_adapter.cpp
  src/model/lora.cpp
  src/lora/lora_adapter.cpp
  src/plan/dense_planner.cpp
  src/engine/kv_page_pool.cpp
  src/kern/cpu_fitq_avx2.cpp
  src/kern/cpu_fitq1_avx2.cpp
  src/kern/cpu_fitq2_avx2.cpp
  src/spec/batch_scheduler_core.cpp
  src/spec/json_grammar.cpp
  src/spec/prose.cpp
  src/cli/bundle_hub.cpp
  src/cli/axd_main.cpp
  src/server/openai_server.cpp
  src/server/protocol_adapters.cpp
  src/ref/dense_ref.cpp
  src/vision/vision_image.cpp
)
target_include_directories(axdhost PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_include_directories(axdhost SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
target_compile_definitions(axdhost PUBLIC CX_ARCH_PACK_NAME="ampere,portable" CX_ARCH_PACK_AMPERE=1 CX_ARCH_PACK_PORTABLE=1 CX_ARCH_HAS_SM80_PLUS=1)
if(WIN32)
  target_link_libraries(axdhost PUBLIC synchronization ws2_32 shell32 secur32 crypt32)
else()
  find_package(Threads REQUIRED)
  target_link_libraries(axdhost PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
endif()

if(AXD_CUDA)
  target_compile_definitions(axdhost PUBLIC AXD_HAVE_CUDA=1 VXD_HAVE_CUDA=1 TXD_HAVE_CUDA=1 ADX_HAVE_CUDA=1 HXD_HAVE_CUDA=1 BXD_HAVE_CUDA=1 VX_HAVE_CUDA=1)
  add_library(axdcuda STATIC
    src/probe/probe_cuda.cu
    src/quant/fitq_encoder_128.cu
    src/quant/vtq_encoder_sm70.cu
    src/quant/xq_encoder.cu
    src/kern/gpu_fitq1.cu
    src/kern/gpu_fitq2.cu
    src/engine/hybrid_engine.cu
    src/engine/fitq1_engine_backend.cu
    src/engine/fitq1_tp2_backend.cu
    src/engine/tp2_engine.cu
    src/engine/pp_engine.cu
    src/vision/vision_encoder.cu
    src/spec/dflash_drafter.cu
    src/spec/speculative.cpp
    src/spec/batch_scheduler.cpp
    src/cli/axd_kcheck.cu
  )
  target_compile_definitions(axdcuda PUBLIC AXD_HAVE_CUDA=1 VXD_HAVE_CUDA=1 TXD_HAVE_CUDA=1 ADX_HAVE_CUDA=1 HXD_HAVE_CUDA=1 BXD_HAVE_CUDA=1 VX_HAVE_CUDA=1 CX_ARCH_PACK_NAME="ampere,portable" CX_ARCH_PACK_AMPERE=1 CX_ARCH_PACK_PORTABLE=1 CX_ARCH_HAS_SM80_PLUS=1)
  if(DEFINED CUDAToolkit_LIBRARY_DIR AND NOT "${CUDAToolkit_LIBRARY_DIR}" STREQUAL "")
    target_compile_definitions(axdcuda PUBLIC "VXD_CUDATOOLKIT_LIBDIR=\"${CUDAToolkit_LIBRARY_DIR}\"")
  endif()
  target_include_directories(axdcuda PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
  target_include_directories(axdcuda SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
  target_link_libraries(axdcuda PUBLIC axdhost CUDA::cudart_static)
  target_link_libraries(axdhost PUBLIC CUDA::cudart_static)

  add_library(fitq_encoder SHARED src/quant/fitq_encoder_128.cu)
  target_compile_definitions(fitq_encoder PRIVATE AXD_FITQ_DLL_EXPORT=1)
  target_link_libraries(fitq_encoder PRIVATE CUDA::cudart_static)

  add_library(vtq_encoder SHARED src/quant/vtq_encoder_sm70.cu)
  target_include_directories(vtq_encoder PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
  target_compile_definitions(vtq_encoder PRIVATE AXD_VTQ_DLL_EXPORT=1)
  target_link_libraries(vtq_encoder PRIVATE CUDA::cudart_static)
endif()

set(_XCEED_WIN_MANIFEST "")
if(MSVC AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/utf8.manifest")
  set(_XCEED_WIN_MANIFEST "${CMAKE_CURRENT_SOURCE_DIR}/cmake/utf8.manifest")
endif()

add_executable(axd src/cli/vx_dense_only_main.cpp ${_XCEED_WIN_MANIFEST})
if(AXD_CUDA)
  target_link_libraries(axd PRIVATE axdcuda axdhost axdcuda)
  if(UNIX AND DEFINED CUDAToolkit_LIBRARY_DIR AND NOT "${CUDAToolkit_LIBRARY_DIR}" STREQUAL "")
    set_target_properties(axd PROPERTIES BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}" INSTALL_RPATH "${CUDAToolkit_LIBRARY_DIR}")
  endif()
else()
  target_link_libraries(axd PRIVATE axdhost)
endif()

# Emit unified `vx` CLI alias alongside `axd` for ecosystem command parity.
add_custom_command(TARGET axd POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "$<TARGET_FILE:axd>"
    "$<TARGET_FILE_DIR:axd>/vx${CMAKE_EXECUTABLE_SUFFIX}"
  COMMENT "Creating unified vx compatibility binary alias"
)

# Standard install layout (`cmake --install <build> --prefix <prefix>`)
install(TARGETS axd RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
install(PROGRAMS "$<TARGET_FILE_DIR:axd>/vx${CMAKE_EXECUTABLE_SUFFIX}"
  DESTINATION "${CMAKE_INSTALL_BINDIR}" OPTIONAL)
if(AXD_CUDA)
  install(TARGETS fitq_encoder vtq_encoder
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
endif()
install(FILES LICENSE THIRD_PARTY_NOTICES.md
  DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/amperexceed-dense" OPTIONAL)
install(FILES scripts/install.sh scripts/install.ps1
  DESTINATION "${CMAKE_INSTALL_DATADIR}/amperexceed-dense/scripts" OPTIONAL)

enable_testing()
add_executable(axd-host-tests tests/test_axd_host.cpp ${_XCEED_WIN_MANIFEST})
if(AXD_CUDA)
  target_link_libraries(axd-host-tests PRIVATE axdcuda axdhost axdcuda)
else()
  target_link_libraries(axd-host-tests PRIVATE axdhost)
endif()
add_test(NAME axd-host-tests COMMAND axd-host-tests)

add_executable(dense_hyper_w3_fixture tests/dense_hyper_w3_fixture.cpp ${_XCEED_WIN_MANIFEST})
if(AXD_CUDA)
  target_link_libraries(dense_hyper_w3_fixture PRIVATE axdcuda axdhost axdcuda)
else()
  target_link_libraries(dense_hyper_w3_fixture PRIVATE axdhost)
endif()
add_test(NAME dense-hyper-w3-fixture COMMAND dense_hyper_w3_fixture)

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_FOUND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_no_global_cuda_static.py")
  add_test(NAME vx-no-global-cuda-static
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_no_global_cuda_static.py"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
endif()
if(Python3_FOUND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_audit_ptxas_spills.py")
  add_test(NAME vx-audit-ptxas-spills-selftest
    COMMAND ${Python3_EXECUTABLE} -I "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_audit_ptxas_spills.py"
      --script "${CMAKE_CURRENT_SOURCE_DIR}/scripts/audit_ptxas_spills.py"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
endif()
