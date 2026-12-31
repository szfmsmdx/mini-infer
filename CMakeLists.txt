cmake_minimum_required(VERSION 3.18)
if(CMAKE_HOST_WIN32 AND NOT DEFINED CMAKE_TOOLCHAIN_FILE
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/windows-cuda.cmake")
    set(CMAKE_TOOLCHAIN_FILE "${CMAKE_CURRENT_SOURCE_DIR}/cmake/windows-cuda.cmake")
endif()
project(mini_infer LANGUAGES CXX)

# GCC 16 defaults to C++20; use this project's C++17 dialect unless explicitly overridden.
if(NOT DEFINED CMAKE_CXX_STANDARD)
    set(CMAKE_CXX_STANDARD 17)
endif()

set(ENABLE_CUDA OFF)
find_package(CUDAToolkit 12.4 QUIET)
if(CUDAToolkit_FOUND)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES 80)
        endif()
        enable_language(CUDA)
        set(ENABLE_CUDA ON)
    endif()
endif()
if(ENABLE_CUDA)
    message(STATUS "CUDA enabled: ${CUDAToolkit_VERSION}")
else()
    message(STATUS "CUDA unavailable (requires Toolkit >= 12.4 and a working CUDA compiler); building CPU only")
endif()

include(FetchContent)
find_package(Threads REQUIRED)
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

find_package(nlohmann_json 3.11 QUIET)
if(NOT nlohmann_json_FOUND)
    FetchContent_Declare(nlohmann_json
        URL https://codeload.github.com/nlohmann/json/tar.gz/refs/tags/v3.11.3
        URL_HASH SHA256=0d8ef5af7f9794e3263480193c491549b2ba6cc74bb018906202ada498a79406
    )
    FetchContent_MakeAvailable(nlohmann_json)
endif()

# 只使用 Minja 的头文件，复用上面的 nlohmann_json，跳过上游示例和测试。
FetchContent_Declare(minja
    URL https://codeload.github.com/ochafik/minja/tar.gz/143465ab2f924f7729a8ca5313a12fb83a106d6d
    URL_HASH SHA256=8f9951345f77d4474826b9b4fedcd7ea3bd521d7c086cd78233e7ecdfec8bc87
    SOURCE_SUBDIR include
)
FetchContent_MakeAvailable(minja)

find_package(yaml-cpp 0.9 CONFIG QUIET)
if(NOT TARGET yaml-cpp::yaml-cpp)
    set(YAML_CPP_BUILD_TOOLS OFF CACHE BOOL "Build yaml-cpp tools")
    FetchContent_Declare(yaml-cpp
        GIT_REPOSITORY https://github.com/jbeder/yaml-cpp.git
        GIT_TAG 56e3bb550c91fd7005566f19c079cb7a503223cf # 0.9.0
    )
    FetchContent_MakeAvailable(yaml-cpp)
endif()

FetchContent_Declare(picosha2
    URL https://codeload.github.com/okdshin/PicoSHA2/tar.gz/161cb3fc4170fa7a3eca9e582cebd27cc4d1fe29
    URL_HASH SHA256=6cf473a00c98298d3ddee0aed853e3c799791f49dbc01c996ea46cb248e85802
)
FetchContent_MakeAvailable(picosha2)

set(UTF8PROC_INSTALL OFF CACHE BOOL "Install utf8proc")
FetchContent_Declare(utf8proc
    URL https://codeload.github.com/JuliaStrings/utf8proc/tar.gz/a1b99daa2a3393884220264c927a48ba1251a9c6
    URL_HASH SHA256=43f09c9d0a2d3fcbb4eba77729dd603b0ac470ccace59a2961f82a8b6323445f
)
FetchContent_MakeAvailable(utf8proc)

set(SAFETENSORS_CPP_BUILD_EXAMPLES OFF CACHE BOOL "")
set(SAFETENSORS_CPP_BUILD_C_API OFF CACHE BOOL "")
set(SAFETENSORS_CPP_CXX_EXCEPTIONS ON CACHE BOOL "")
FetchContent_Declare(safetensors_cpp_src
    GIT_REPOSITORY https://github.com/syoyo/safetensors-cpp.git
    GIT_TAG af90b6c3006cdcecf8b7d7254f5f32d301728acc
)
FetchContent_MakeAvailable(safetensors_cpp_src)
if(MINGW)
    # Upstream uses _wopen and stdio_filebuf without their MinGW headers.
    target_compile_options(safetensors_cpp PRIVATE "SHELL:-include fcntl.h" "SHELL:-include ext/stdio_filebuf.h")
endif()

add_library(mini_infer STATIC
    src/core/autograd/autograd.cpp
    src/core/autograd/tensor_autograd.cpp
    src/core/runtime/cgroup_memory.cpp
    src/core/runtime/cpu_affinity.cpp
    src/core/runtime/cpu_info.cpp
    src/core/runtime/device_context.cpp
    src/core/runtime/environment.cpp
    src/core/runtime/memory.cpp
    src/core/tensor/check.cpp
    src/core/tensor/print.cpp
    src/core/tensor/tensor.cpp

    src/backend/cpu/activation.cpp
    src/backend/cpu/causal_attention.cpp
    src/backend/cpu/paged_causal_attention.cpp
    src/backend/cpu/copy.cpp
    src/backend/cpu/cross_entropy.cpp
    src/backend/cpu/elementwise.cpp
    src/backend/cpu/embedding.cpp
    src/backend/cpu/fill.cpp
    src/backend/cpu/greedy_sample.cpp
    src/backend/cpu/matmul.cpp
    src/backend/cpu/packed_matmul.cpp
    src/backend/cpu/norm.cpp
    src/backend/cpu/reduction.cpp
    src/backend/cpu/register.cpp
    src/backend/cpu/rope.cpp
    src/backend/dispatch.cpp

    src/ops/activation/activation.cpp
    src/ops/activation/softmax.cpp
    src/ops/attention/causal_attention.cpp
    src/ops/attention/paged_causal_attention.cpp
    src/ops/copy/copy.cpp
    src/ops/elementwise/elementwise.cpp
    src/ops/embedding/embedding.cpp
    src/ops/fill/fill.cpp
    src/ops/layout/layout.cpp
    src/ops/loss_fn/cross_entropy.cpp
    src/ops/matmul/matmul.cpp
    src/ops/norm/norm.cpp
    src/ops/position_embedding/rope.cpp
    src/ops/reduction/reduction.cpp
    src/ops/sample/greedy_sample.cpp

    src/nn/models/gpt.cpp
    src/nn/models/llama.cpp
    src/nn/models/layers/simple_decoder_layer.cpp
    src/nn/models/model.cpp
    src/nn/modules/embedding.cpp
    src/nn/modules/linear.cpp
    src/nn/modules/module.cpp
    src/nn/modules/rmsnorm.cpp
    src/nn/modules/weight_init.cpp

    src/inference/async_engine.cpp
    src/inference/block_manager.cpp
    src/inference/buffer_manager.cpp
    src/inference/cache_manager.cpp
    src/inference/engine.cpp
    src/inference/model_input.cpp
    src/inference/request.cpp
    src/inference/scheduler.cpp
    src/inference/worker.cpp

    src/config/config_parser.cpp
    src/config/inference_config/inference_config.cpp
    src/config/inference_config/sampling_config.cpp
    src/config/model_config/model_config.cpp
    src/config/model_config/gpt_config.cpp
    src/config/model_config/llama_config.cpp

    src/io/model_loader.cpp
    src/io/tokenizer_loader.cpp
    src/io/weight_loader.cpp

    src/optim/adam.cpp
    src/optim/optimizer.cpp
    src/optim/sgd.cpp

    src/tokenizer/gpt2_tokenizer.cpp
    src/tokenizer/tokenizer.cpp

    src/utils/logger.cpp
)

target_link_libraries(mini_infer
    PUBLIC yaml-cpp::yaml-cpp nlohmann_json::nlohmann_json Threads::Threads
    PRIVATE picosha2 safetensors_cpp utf8proc
)
find_package(OpenMP QUIET COMPONENTS CXX)
if(OpenMP_CXX_FOUND)
    target_link_libraries(mini_infer PRIVATE OpenMP::OpenMP_CXX)
endif()
target_include_directories(mini_infer
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_include_directories(mini_infer SYSTEM PRIVATE ${minja_SOURCE_DIR}/include)

option(ENABLE_PROFILING "Enable NVTX annotations for NVIDIA Nsight" OFF)
option(ENABLE_METRICS "Enable the server's optional Prometheus endpoint" OFF)
if(ENABLE_PROFILING)
    if(NOT ENABLE_CUDA)
        message(FATAL_ERROR "ENABLE_PROFILING requires a CUDA build with NVTX 3 headers")
    endif()
    target_sources(mini_infer PRIVATE src/core/profiler/profiler.cpp)
    target_compile_definitions(mini_infer PUBLIC ENABLE_PROFILING=1)
    target_link_libraries(mini_infer PRIVATE ${CMAKE_DL_LIBS})
endif()

if(ENABLE_CUDA)
    target_sources(mini_infer PRIVATE
        src/backend/cuda/register.cu
        src/backend/cuda/cuda_layout.cpp
        src/backend/cuda/activation.cu
        src/backend/cuda/elementwise.cu
        src/backend/cuda/norm.cu
        src/backend/cuda/copy.cu
        src/backend/cuda/fill.cu
        src/backend/cuda/matmul.cu
        src/backend/cuda/reduction.cu
        src/backend/cuda/rope.cu
        src/backend/cuda/causal_attention.cu
        src/backend/cuda/paged_causal_attention.cu
        src/backend/cuda/cross_entropy.cu
        src/backend/cuda/embedding.cu
        src/backend/cuda/greedy_sample.cu
    )
    set_target_properties(mini_infer PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    target_link_libraries(mini_infer PUBLIC CUDA::cudart)
    target_compile_definitions(mini_infer PUBLIC ENABLE_CUDA=1)
endif()

target_compile_features(mini_infer PUBLIC cxx_std_17)

add_executable(offline_inference examples/offline_inference.cpp)
target_link_libraries(offline_inference PRIVATE mini_infer)

add_executable(train_gpt EXCLUDE_FROM_ALL examples/nanogpt/train_gpt.cpp)
target_link_libraries(train_gpt PRIVATE mini_infer)
target_include_directories(train_gpt PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
add_executable(chat_gpt EXCLUDE_FROM_ALL examples/nanogpt/chat_gpt.cpp)
target_link_libraries(chat_gpt PRIVATE mini_infer)
target_include_directories(chat_gpt PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(MSVC)
    target_compile_options(mini_infer PUBLIC
        "$<$<COMPILE_LANGUAGE:CXX>:/utf-8>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>"
    )
endif()

include(CTest)
option(BUILD_SERVER "Build the HTTP inference server" ${BUILD_TESTING})
# 在线日志和 Prometheus 共享基础计数器；纯离线构建不引入统计路径。
if(BUILD_SERVER OR ENABLE_METRICS)
    target_sources(mini_infer PRIVATE src/core/profiler/metrics.cpp)
    target_compile_definitions(mini_infer PUBLIC ENABLE_SERVER_STATS=1)
endif()
if(ENABLE_METRICS)
    target_sources(mini_infer PRIVATE src/core/profiler/prometheus.cpp)
    target_compile_definitions(mini_infer PUBLIC ENABLE_METRICS=1)
endif()
if(BUILD_SERVER)
    add_subdirectory(src/server)
endif()

option(BUILD_BENCHMARKS "Build performance benchmarks" OFF)
option(BUILD_CUDA_BENCHMARKS "Build CUDA performance benchmarks" OFF)
option(BUILD_INFERENCE_BENCHMARKS "Build offline latency and throughput benchmarks" OFF)
option(BUILD_LLAMA_BENCHMARKS "Build llama.cpp tools for offline comparisons" OFF)
if(BUILD_CUDA_BENCHMARKS AND NOT ENABLE_CUDA)
    message(FATAL_ERROR "BUILD_CUDA_BENCHMARKS requires a working CUDA compiler and Toolkit >= 12.4")
endif()
if(BUILD_BENCHMARKS OR BUILD_CUDA_BENCHMARKS OR BUILD_LLAMA_BENCHMARKS)
    add_subdirectory(3rdparty)
endif()
if(BUILD_BENCHMARKS OR BUILD_CUDA_BENCHMARKS)
    add_subdirectory(benchmarks/ops)
endif()
if(ENABLE_PROFILING)
    add_subdirectory(profile/ops)
endif()
if(BUILD_INFERENCE_BENCHMARKS OR BUILD_LLAMA_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
