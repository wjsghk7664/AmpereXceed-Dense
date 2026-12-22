cmake_minimum_required(VERSION 3.24)
project(AmpereXceedDense VERSION 0.7.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(AXD_CUDA "Enable CUDA Ampere sm_86 / sm_80 GPU execution, FITQ-128 & FITQ 1.0 engines" ON)
option(AXD_WERROR "Treat compiler warnings as errors" OFF)
option(AXD_PTXAS_AUDIT "Emit single-threaded -Xptxas=-v register/spill logs for zero-spill CI audit" OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(MSVC)
  add_compile_options(
    "$<$<COMPILE_LANGUAGE:CXX>:/W4;/permissive-;/utf-8;/Zc:__cplusplus;/EHsc;/bigobj;/arch:AVX2>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/Zc:__cplusplus,/EHsc,/permissive-,/bigobj,/arch:AVX2,/wd4100,/wd4189,/wd4244,/wd4267,/wd4324,/wd4456,/wd4458>"
  )
  if(AXD_WERROR)
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/WX>")
  endif()
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
else()
  add_compile_options(
    "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wno-unused-parameter;-mavx2;-mfma;-mf16c;-ffp-contract=off>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-Wno-deprecated-gpu-targets;-Xcompiler=-mavx2,-mfma,-mf16c,-ffp-contract=off>"
  )
  if(AXD_WERROR)
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-Werror>")
  endif()
endif()
if(AXD_PTXAS_AUDIT)
  add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:--threads;1;-Xptxas=-v>")
endif()

set(_AXD_BUILD_ID "0.7.0-sm86")
set_source_files_properties(
  src/platform/platform_common.cpp
  PROPERTIES COMPILE_DEFINITIONS "VX_BUILD_ID=\"${_AXD_BUILD_ID}\""
)
set_source_files_properties(
  src/probe/probe_host.cpp
  src/probe/probe_cuda.cu
  PROPERTIES COMPILE_DEFINITIONS
    "VX_VERSION_STR=\"${PROJECT_VERSION}\";CX_BRAND_NAME=\"AmpereXceed-Dense\";CX_BRAND_SLUG=\"amperexceed-dense\""
)

if(AXD_CUDA)
  # Primary target: Ampere Consumer sm_86 (RTX 3050..3090 Ti / A4000 / A4500 / A6000) + Ampere Datacenter sm_80 (A100 / CMP 170HX).
  find_package(CUDAToolkit REQUIRED)
  if(NOT DEFINED AXD_CUDA_ARCH)
    set(AXD_CUDA_ARCH "86-real;80-real")
  endif()
  set(CMAKE_CUDA_ARCHITECTURES "${AXD_CUDA_ARCH}")
  set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
  if(MSVC)
    add_link_options(
      "$<$<CONFIG:Debug>:/NODEFAULTLIB:LIBCMTD>"
      "$<$<NOT:$<CONFIG:Debug>>:/NODEFAULTLIB:LIBCMT>"
    )
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_EXTENSIONS OFF)
  list(JOIN AXD_CUDA_ARCH "," _axd_arch_csv)
  set_source_files_properties(
    src/probe/probe_cuda.cu
    PROPERTIES COMPILE_DEFINITIONS
      "VX_VERSION_STR=\"${PROJECT_VERSION}\";CX_BRAND_NAME=\"AmpereXceed-Dense\";CX_BRAND_SLUG=\"amperexceed-dense\";VX_COMPILED_CUDA_ARCHS=\"${_axd_arch_csv}\""
  )
  message(STATUS "AmpereXceed-Dense CUDA ${CUDAToolkit_VERSION} architectures: ${CMAKE_CUDA_ARCHITECTURES}")
endif()

add_library(axdhost STATIC
  src/platform/platform_common.cpp
  src/platform/platform_linux.cpp
  src/platform/platform_windows.cpp
  src/core/ggml_types.cpp
  src/core/json.cpp
  src/core/sha256.cpp
  src/gguf/gguf.cpp
  src/fitq/fitq_file.cpp
  src/fitq/fitq_dense_model.cpp
  src/probe/probe_host.cpp
  src/quant/dequant.cpp
  src/tokenizer/tokenizer.cpp
  src/model/dense_model.cpp
  src/model/lora.cpp
  src/plan/dense_planner.cpp
  src/kern/cpu_fitq_avx2.cpp
  src/kern/cpu_fitq1_avx2.cpp
  src/spec/json_grammar.cpp
  src/spec/prose.cpp
  src/server/openai_server.cpp
  src/ref/dense_ref.cpp
  src/vision/vision_image.cpp
)
target_include_directories(axdhost PUBLIC src third_party)
if(WIN32)
  target_link_libraries(axdhost PUBLIC synchronization ws2_32 shell32 winhttp)
else()
  find_package(Threads REQUIRED)
  target_link_libraries(axdhost PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
endif()

if(AXD_CUDA)
  target_compile_definitions(axdhost PUBLIC AXD_HAVE_CUDA=1)
  add_library(axdcuda STATIC
    src/probe/probe_cuda.cu
    src/quant/fitq_encoder_128.cu
    src/quant/vtq_encoder_sm70.cu
    src/kern/gpu_fitq1.cu
    src/engine/hybrid_engine.cu
    src/engine/fitq1_engine_backend.cu
    src/vision/vision_encoder.cu
    src/spec/dflash_drafter.cu
    src/spec/speculative.cpp
    src/spec/batch_scheduler.cpp
    src/cli/axd_kcheck.cu
  )
  target_compile_definitions(axdcuda PUBLIC AXD_HAVE_CUDA=1 VX_HAVE_CUDA=1)
  target_include_directories(axdcuda PUBLIC src)
  target_link_libraries(axdcuda PUBLIC axdhost CUDA::cudart_static)
  target_link_libraries(axdhost PUBLIC CUDA::cudart_static)

  add_library(fitq_encoder SHARED src/quant/fitq_encoder_128.cu)
  target_compile_definitions(fitq_encoder PRIVATE AXD_FITQ_DLL_EXPORT=1)
  target_link_libraries(fitq_encoder PRIVATE CUDA::cudart_static)
endif()

set(_AXD_WIN_MANIFEST "")
if(MSVC)
  set(_AXD_WIN_MANIFEST "${CMAKE_CURRENT_SOURCE_DIR}/cmake/utf8.manifest")
endif()

add_executable(axd src/cli/axd_main.cpp ${_AXD_WIN_MANIFEST})
if(AXD_CUDA)
  target_link_libraries(axd PRIVATE axdcuda axdhost axdcuda)
else()
  target_link_libraries(axd PRIVATE axdhost)
endif()

enable_testing()
add_executable(axd-host-tests tests/test_axd_host.cpp ${_AXD_WIN_MANIFEST})
if(AXD_CUDA)
  target_link_libraries(axd-host-tests PRIVATE axdcuda axdhost axdcuda)
else()
  target_link_libraries(axd-host-tests PRIVATE axdhost)
endif()
add_test(NAME axd-host-tests COMMAND axd-host-tests)

add_executable(axd-hyper-w3-policy-fixture tests/hyper_w3_policy_fixture.cpp ${_AXD_WIN_MANIFEST})
target_link_libraries(axd-hyper-w3-policy-fixture PRIVATE axdhost)
add_test(NAME axd-hyper-w3-policy-fixture COMMAND axd-hyper-w3-policy-fixture)

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
  add_test(
    NAME axd-ptxas-audit-selftest
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_audit_ptxas_spills.py
      --script ${CMAKE_CURRENT_SOURCE_DIR}/scripts/audit_ptxas_spills.py
  )
endif()
