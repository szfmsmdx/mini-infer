include(FetchContent)
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

set(BUILD_SHARED_LIBS OFF)
set(GGML_BUILD_TESTS OFF)
set(GGML_BUILD_EXAMPLES OFF)
set(GGML_METAL OFF)
if(BUILD_CUDA_BENCHMARKS OR (BUILD_LLAMA_BENCHMARKS AND ENABLE_CUDA))
    set(GGML_CUDA ON)
    # Match the default set by llama.cpp when adding its ggml subdirectory.
    set(GGML_CUDA_GRAPHS_DEFAULT ON)
endif()
set(LLAMA_CPP_REVISION 401563f10ec60754e688cd3165c1343cf4be9642)
set(LLAMA_CPP_REVISION ${LLAMA_CPP_REVISION} PARENT_SCOPE)
if(NOT FETCHCONTENT_SOURCE_DIR_LLAMA_CPP)
    # The archive has no .git directory from which ggml can read its revision.
    set(GIT_EXE "")
    set(GGML_BUILD_COMMIT ${LLAMA_CPP_REVISION})
endif()

FetchContent_Declare(llama_cpp
    URL https://codeload.github.com/ggml-org/llama.cpp/tar.gz/${LLAMA_CPP_REVISION}
    SOURCE_SUBDIR ggml
)
FetchContent_MakeAvailable(llama_cpp)

if(BUILD_LLAMA_BENCHMARKS)
    # Upstream reuses the ggml target above. Add only the two benchmark tools.
    set(LLAMA_BUILD_COMMON ON)
    set(LLAMA_BUILD_TOOLS OFF)
    set(LLAMA_OPENSSL OFF)
    if(NOT EXISTS "${llama_cpp_SOURCE_DIR}/.git")
        # Otherwise git in an extracted source tree may report mini-infer's HEAD.
        if(FETCHCONTENT_SOURCE_DIR_LLAMA_CPP)
            set(LLAMA_BUILD_COMMIT unknown)
        else()
            set(LLAMA_BUILD_COMMIT ${LLAMA_CPP_REVISION})
        endif()
        set(LLAMA_BUILD_NUMBER 0)
    endif()
    add_subdirectory("${llama_cpp_SOURCE_DIR}" "${llama_cpp_BINARY_DIR}/llama" EXCLUDE_FROM_ALL)

    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/benchmarks")
    if(MSVC)
        add_compile_options(/utf-8)
    endif()
    foreach(tool llama-bench batched-bench)
        add_subdirectory("${llama_cpp_SOURCE_DIR}/tools/${tool}" "${llama_cpp_BINARY_DIR}/tools/${tool}")
    endforeach()
endif()
