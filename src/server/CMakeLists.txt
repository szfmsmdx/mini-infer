# HTTP 依赖只供服务端和对应的测试使用。
set(HTTPLIB_INSTALL OFF)
set(HTTPLIB_USE_OPENSSL_IF_AVAILABLE OFF)
set(HTTPLIB_USE_ZLIB_IF_AVAILABLE OFF)
set(HTTPLIB_USE_BROTLI_IF_AVAILABLE OFF)
set(HTTPLIB_USE_ZSTD_IF_AVAILABLE OFF)
FetchContent_Declare(httplib
    URL https://codeload.github.com/yhirose/cpp-httplib/tar.gz/1f59c57662156cc07bd7638b68534d90b430dff1
    URL_HASH SHA256=3ac45e4c76297393eda99822bae1d5c6b8b57c08b0a473911be424a92687a0fa
)
FetchContent_MakeAvailable(httplib)

add_library(mini_infer_http STATIC server.cpp stats_log.cpp)
target_include_directories(mini_infer_http PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(mini_infer_http PUBLIC mini_infer httplib::httplib)

add_executable(mini_infer_server main.cpp)
target_link_libraries(mini_infer_server PRIVATE mini_infer_http)
