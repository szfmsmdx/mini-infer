add_library(inference_bench_common STATIC bench_common.cpp model_bench.cpp)
target_link_libraries(inference_bench_common PUBLIC mini_infer)
target_include_directories(inference_bench_common PRIVATE ${PROJECT_SOURCE_DIR}/src)

find_package(Git QUIET)
if(Git_FOUND AND EXISTS "${PROJECT_SOURCE_DIR}/.git")
    execute_process(COMMAND "${GIT_EXECUTABLE}" describe --always --dirty
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}" OUTPUT_VARIABLE MINI_REVISION
        OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
endif()
if(NOT MINI_REVISION)
    set(MINI_REVISION unknown)
endif()
target_compile_definitions(inference_bench_common PRIVATE BENCH_MINI_REVISION="${MINI_REVISION}")

add_executable(latency latency.cpp)
add_executable(throughput throughput.cpp continuous.cpp)
target_include_directories(throughput PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(latency PRIVATE inference_bench_common)
target_link_libraries(throughput PRIVATE inference_bench_common)

if(BUILD_TESTING)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME offline_benchmark_test
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_offline.py"
                    $<TARGET_FILE:latency> $<TARGET_FILE:throughput>)
    endif()
endif()
