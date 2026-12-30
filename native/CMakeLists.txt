cmake_minimum_required(VERSION 3.16)
project(AETHERFRAME_native CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(ENGINE_SRC engine/engine.cpp engine/upscaler.cpp engine/selftest.cpp engine/pacing_test.cpp engine/budget_test.cpp)

if(WIN32)
  enable_language(RC)           # the program icon + version info (win/aetherframe.rc)
  include(cmake/embed_shaders.cmake)
  # the HLSL kernels are compiled into the exe as text and compiled by the GPU driver stack at start-up: one self-contained file
  embed_shaders(${CMAKE_BINARY_DIR}/embedded_shaders.cpp
    ${CMAKE_SOURCE_DIR}/shaders/aether_kernels.hlsl
    ${CMAKE_SOURCE_DIR}/shaders/aether_ai.hlsl
    ${CMAKE_SOURCE_DIR}/shaders/aether_tables.hlsli)
  add_executable(aetherframe WIN32
    win/main.cpp win/gui.cpp win/app.cpp win/d3d11_backend.cpp win/capture_dxgi.cpp win/presenter.cpp win/osd.cpp win/log.cpp win/sysmon.cpp win/plugins.cpp win/support.cpp
    win/aetherframe.rc
    ${ENGINE_SRC} ${CMAKE_BINARY_DIR}/embedded_shaders.cpp)
  set_target_properties(aetherframe PROPERTIES OUTPUT_NAME AETHERFRAME)
  target_include_directories(aetherframe PRIVATE win)
  target_link_libraries(aetherframe PRIVATE d3d11 dxgi user32 gdi32 shell32 winhttp)
  if(DEFINED ENV{AE_VERSION})
    target_compile_definitions(aetherframe PRIVATE AE_VERSION_STR="$ENV{AE_VERSION}")
  endif()
  target_compile_definitions(aetherframe PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN UNICODE _UNICODE)
  if(MSVC)
    target_compile_options(aetherframe PRIVATE /W3 /utf-8)
    target_compile_definitions(aetherframe PRIVATE _CRT_SECURE_NO_WARNINGS)
    # static CRT: no Visual C++ redistributable needed on the user's machine
    set_property(TARGET aetherframe PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
  else()
    target_compile_options(aetherframe PRIVATE -Wall -O2)
    target_link_options(aetherframe PRIVATE -static -static-libgcc -static-libstdc++ -mwindows)
    target_link_libraries(aetherframe PRIVATE comctl32)
  endif()
endif()

# CPU reference tool: the SAME HLSL kernels compiled as C++. Needs GCC (single-precision constants flag); not built with MSVC.
option(AE_SANITIZE "Build the CPU tools with AddressSanitizer + UndefinedBehaviorSanitizer" OFF)
option(AE_BUILD_CPU_TOOLS "Build ae_cpu_test (CPU reference, unit tests, self-test)" ON)
if(AE_BUILD_CPU_TOOLS AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  add_executable(ae_cpu_test cpu_ref/ae_cpu_test.cpp cpu_ref/cpu_backend.cpp ${ENGINE_SRC})
  set_source_files_properties(cpu_ref/cpu_backend.cpp PROPERTIES COMPILE_OPTIONS "-fsingle-precision-constant;-ffp-contract=off")
  target_compile_options(ae_cpu_test PRIVATE -O2 -Wall)
  if(AE_SANITIZE)
    target_compile_options(ae_cpu_test PRIVATE -g -fsanitize=address,undefined -fno-sanitize-recover=all)
    target_link_options(ae_cpu_test PRIVATE -fsanitize=address,undefined)
  endif()
endif()
