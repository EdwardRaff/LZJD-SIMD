cmake_minimum_required(VERSION 3.20)
project(lzjd_simd VERSION 1.0 LANGUAGES C)

include(CheckCCompilerFlag)
include(CheckCSourceCompiles)
include(CTest)
include(FetchContent)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

set(LZJD_DIGEST_VARIANT "native" CACHE STRING
    "Digest implementation used by the main lzjd binary")
set_property(CACHE LZJD_DIGEST_VARIANT PROPERTY STRINGS
    native scalar_sentinel simde_group direct_bitmap bucketed_quotient
    bucketed_quotient_prefix_skip bucketed_quotient_avx2
    bucketed_quotient16_avx2 bucketed_quotient_avx2_group_overflow
    bucketed_quotient_prefix_skip_avx2
    bucketed_quotient16_prefix_skip_avx2
    bucketed_quotient_prefix_skip_avx2_group_overflow
    bucketed_quotient_prefix_skip_speculative_scalar_pack_avx2
    bucketed_quotient_prefix_skip_speculative_avx2
    bucketed_quotient_prefix_skip_speculative_single_load_avx2)

set(LZJD_INTERSECTION_VARIANT "native" CACHE STRING
    "Default digest-intersection implementation")
set(LZJD_INTERSECTION_VARIANTS
    native scalar exact2_simde128 exact4_simde128 exact4_simde256
    exact8_simde256 exact8_simde512 inoue_simde128 low16_simde128
    rebased_sat16_simde odd_even_simde512 conflict_simde512)
set_property(CACHE LZJD_INTERSECTION_VARIANT PROPERTY STRINGS
    ${LZJD_INTERSECTION_VARIANTS})
if(NOT LZJD_INTERSECTION_VARIANT IN_LIST LZJD_INTERSECTION_VARIANTS)
    message(FATAL_ERROR
        "Unknown LZJD_INTERSECTION_VARIANT=${LZJD_INTERSECTION_VARIANT}")
endif()

option(LZJD_BUILD_TOOLS "Build research support tools" OFF)
option(LZJD_FETCH_SIMDE "Fetch SIMDe v0.8.2 when it is not installed" ON)
option(LZJD_NATIVE_OPTIMIZATION "Compile for the current machine" ON)

find_package(Threads REQUIRED)
find_path(SIMDE_INCLUDE_DIR simde/x86/avx2.h
    HINTS ENV SIMDE_ROOT PATH_SUFFIXES include)
if(NOT SIMDE_INCLUDE_DIR AND LZJD_FETCH_SIMDE)
    FetchContent_Declare(simde
        GIT_REPOSITORY https://github.com/simd-everywhere/simde.git
        GIT_TAG 71fd833d9666141edcd1d3c109a80e228303d8d7)
    FetchContent_MakeAvailable(simde)
    set(SIMDE_INCLUDE_DIR "${simde_SOURCE_DIR}")
endif()

if(NOT SIMDE_INCLUDE_DIR)
    message(FATAL_ERROR
        "SIMDe headers not found. Set SIMDE_ROOT or enable LZJD_FETCH_SIMDE.")
endif()

set(LZJD_NATIVE_FLAGS "")
if(LZJD_NATIVE_OPTIMIZATION)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$")
        check_c_compiler_flag("-mcpu=native" LZJD_HAS_MCPU_NATIVE)
        if(LZJD_HAS_MCPU_NATIVE)
            list(APPEND LZJD_NATIVE_FLAGS -mcpu=native)
        endif()
    else()
        check_c_compiler_flag("-march=native" LZJD_HAS_MARCH_NATIVE)
        if(LZJD_HAS_MARCH_NATIVE)
            list(APPEND LZJD_NATIVE_FLAGS -march=native)
        endif()
    endif()
endif()

set(LZJD_NATIVE_SIMD "scalar")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$")
    set(LZJD_NATIVE_SIMD "neon")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64|i.86)$")
    set(_saved_required_flags "${CMAKE_REQUIRED_FLAGS}")
    string(JOIN " " _native_required_flags ${LZJD_NATIVE_FLAGS})
    set(CMAKE_REQUIRED_FLAGS "${CMAKE_REQUIRED_FLAGS} ${_native_required_flags}")
    check_c_source_compiles(
        "#ifndef __AVX512F__\n#error AVX-512F unavailable\n#endif\nint main(void){return 0;}"
        LZJD_NATIVE_HAS_AVX512F)
    check_c_source_compiles(
        "#ifndef __AVX2__\n#error AVX2 unavailable\n#endif\nint main(void){return 0;}"
        LZJD_NATIVE_HAS_AVX2)
    check_c_source_compiles(
        "#ifndef __SSE2__\n#error SSE2 unavailable\n#endif\nint main(void){return 0;}"
        LZJD_NATIVE_HAS_SSE2)
    set(CMAKE_REQUIRED_FLAGS "${_saved_required_flags}")
    if(LZJD_NATIVE_HAS_AVX512F)
        set(LZJD_NATIVE_SIMD "avx512")
    elseif(LZJD_NATIVE_HAS_AVX2)
        set(LZJD_NATIVE_SIMD "avx2")
    elseif(LZJD_NATIVE_HAS_SSE2)
        set(LZJD_NATIVE_SIMD "sse2")
    endif()
endif()

add_library(lzjd_options INTERFACE)
target_include_directories(lzjd_options INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/digest"
    "${SIMDE_INCLUDE_DIR}")
target_compile_options(lzjd_options INTERFACE
    -O3 ${LZJD_NATIVE_FLAGS}
    -Wall -Wextra -Wpedantic -Wno-psabi)

set(LZJD_INTERSECTION_SOURCES
    src/intersection/intersection_scalar.c
    src/intersection/intersection_exact2_simde128.c
    src/intersection/intersection_exact4_simde128.c
    src/intersection/intersection_exact4_simde256.c
    src/intersection/intersection_exact8_simde256.c
    src/intersection/intersection_exact8_simde512.c
    src/intersection/intersection_inoue_simde128.c
    src/intersection/intersection_low16_simde128.c
    src/intersection/intersection_rebased_sat16_simde.c
    src/intersection/intersection_odd_even_simde512.c
    src/intersection/intersection_conflict_simde512.c
    src/intersection/intersection_registry.c)

add_library(lzjd_intersections STATIC ${LZJD_INTERSECTION_SOURCES})
target_link_libraries(lzjd_intersections PUBLIC lzjd_options)
target_compile_definitions(lzjd_intersections PRIVATE
    LZJD_CONFIGURED_INTERSECTION="${LZJD_INTERSECTION_VARIANT}")

set(DIGEST_scalar_sentinel src/digest/lzjd_set_scalar_sentinel.c)
set(DIGEST_simde_group src/digest/lzjd_set_simde_group.c)
set(DIGEST_direct_bitmap src/digest/lzjd_set_direct_bitmap.c)
set(DIGEST_bucketed_quotient src/digest/lzjd_set_bucketed_quotient.c)
set(DIGEST_bucketed_quotient_prefix_skip
    src/digest/lzjd_set_bucketed_quotient_prefix_skip.c)
set(DIGEST_bucketed_quotient_avx2
    src/digest/lzjd_set_bucketed_quotient_avx2.c)
set(DIGEST_bucketed_quotient16_avx2
    src/digest/lzjd_set_bucketed_quotient16_avx2.c)
set(DIGEST_bucketed_quotient_avx2_group_overflow
    src/digest/lzjd_set_bucketed_quotient_avx2_group_overflow.c)
set(DIGEST_bucketed_quotient_prefix_skip_avx2
    src/digest/lzjd_set_bucketed_quotient_prefix_skip_avx2.c)
set(DIGEST_bucketed_quotient16_prefix_skip_avx2
    src/digest/lzjd_set_bucketed_quotient16_prefix_skip_avx2.c)
set(DIGEST_bucketed_quotient_prefix_skip_avx2_group_overflow
    src/digest/lzjd_set_bucketed_quotient_prefix_skip_avx2_group_overflow.c)
set(DIGEST_bucketed_quotient_prefix_skip_speculative_scalar_pack_avx2
    src/digest/lzjd_set_bucketed_quotient_prefix_skip_speculative_scalar_pack_avx2.c)
set(DIGEST_bucketed_quotient_prefix_skip_speculative_avx2
    src/digest/lzjd_set_bucketed_quotient_prefix_skip_speculative_avx2.c)
set(DIGEST_bucketed_quotient_prefix_skip_speculative_single_load_avx2
    src/digest/lzjd_set_bucketed_quotient_prefix_skip_speculative_single_load_avx2.c)

if(LZJD_DIGEST_VARIANT STREQUAL "native")
    if(LZJD_NATIVE_SIMD STREQUAL "neon"
            OR LZJD_NATIVE_SIMD STREQUAL "avx2"
            OR LZJD_NATIVE_SIMD STREQUAL "avx512")
        set(LZJD_SELECTED_DIGEST
            bucketed_quotient_prefix_skip_speculative_single_load_avx2)
    else()
        set(LZJD_SELECTED_DIGEST scalar_sentinel)
    endif()
else()
    set(LZJD_SELECTED_DIGEST "${LZJD_DIGEST_VARIANT}")
endif()
if(NOT DEFINED DIGEST_${LZJD_SELECTED_DIGEST})
    message(FATAL_ERROR "Unknown LZJD_DIGEST_VARIANT=${LZJD_DIGEST_VARIANT}")
endif()

function(add_lzjd_executable target source_key exclude_from_all)
    if(exclude_from_all)
        add_executable(${target} EXCLUDE_FROM_ALL
            src/lzjd_cli.c ${DIGEST_${source_key}})
    else()
        add_executable(${target} src/lzjd_cli.c ${DIGEST_${source_key}})
    endif()
    target_link_libraries(${target} PRIVATE
        lzjd_intersections lzjd_options Threads::Threads)
endfunction()

add_lzjd_executable(lzjd "${LZJD_SELECTED_DIGEST}" FALSE)

set(LZJD_VARIANT_TARGETS "")
foreach(variant IN ITEMS
        scalar_sentinel simde_group direct_bitmap bucketed_quotient
        bucketed_quotient_prefix_skip bucketed_quotient_avx2
        bucketed_quotient16_avx2 bucketed_quotient_avx2_group_overflow
        bucketed_quotient_prefix_skip_avx2
        bucketed_quotient16_prefix_skip_avx2
        bucketed_quotient_prefix_skip_avx2_group_overflow
        bucketed_quotient_prefix_skip_speculative_scalar_pack_avx2
        bucketed_quotient_prefix_skip_speculative_avx2
        bucketed_quotient_prefix_skip_speculative_single_load_avx2)
    set(target "lzjd_set_${variant}")
    add_lzjd_executable(${target} "${variant}" TRUE)
    list(APPEND LZJD_VARIANT_TARGETS ${target})
endforeach()
add_custom_target(digest_variants DEPENDS ${LZJD_VARIANT_TARGETS})

add_executable(lzjd_intersection_test EXCLUDE_FROM_ALL lzjd_intersection_test.c)
target_link_libraries(lzjd_intersection_test PRIVATE lzjd_intersections lzjd_options)
add_test(NAME signed_intersection_kernels COMMAND lzjd_intersection_test)

add_executable(lzjd_known_answer_test EXCLUDE_FROM_ALL
    tests/lzjd_known_answer_test.c ${DIGEST_${LZJD_SELECTED_DIGEST}})
target_link_libraries(lzjd_known_answer_test PRIVATE
    lzjd_intersections lzjd_options Threads::Threads)
add_test(NAME known_jlzjd_digest_and_overlap COMMAND lzjd_known_answer_test)

add_executable(lzjd_corpus_pairs EXCLUDE_FROM_ALL lzjd_corpus_pairs.c)
target_link_libraries(lzjd_corpus_pairs PRIVATE lzjd_intersections lzjd_options)
add_executable(lzjd_intersection_bench EXCLUDE_FROM_ALL lzjd_intersection_bench.c)
target_link_libraries(lzjd_intersection_bench PRIVATE lzjd_intersections lzjd_options)

if(LZJD_BUILD_TOOLS)
    add_executable(lzjd_file_entropy tools/lzjd_file_entropy.c)
    target_link_libraries(lzjd_file_entropy PRIVATE lzjd_options m)
    add_executable(lzjd_analyze_prefix_coverage
        tools/lzjd_analyze_prefix_coverage.c)
    target_link_libraries(lzjd_analyze_prefix_coverage PRIVATE lzjd_options)
    add_executable(lzjd_k3_accept_stats tools/lzjd_k3_accept_stats.c)
    target_link_libraries(lzjd_k3_accept_stats PRIVATE lzjd_options)
    add_executable(lzjd_precompute_sequence tools/lzjd_precompute_sequence.c)
    target_link_libraries(lzjd_precompute_sequence PRIVATE lzjd_options)
    add_executable(lzjd_replay_costs tools/lzjd_replay_costs.c)
    target_link_libraries(lzjd_replay_costs PRIVATE lzjd_options)
    add_custom_target(research_tools DEPENDS
        lzjd_file_entropy lzjd_analyze_prefix_coverage
        lzjd_k3_accept_stats lzjd_precompute_sequence lzjd_replay_costs)
endif()

message(STATUS "LZJD digest selection: ${LZJD_SELECTED_DIGEST}")
message(STATUS "LZJD intersection selection: ${LZJD_INTERSECTION_VARIANT}")
message(STATUS "LZJD native SIMD tier: ${LZJD_NATIVE_SIMD}")
message(STATUS "SIMDe include directory: ${SIMDE_INCLUDE_DIR}")

install(TARGETS lzjd RUNTIME DESTINATION bin)
