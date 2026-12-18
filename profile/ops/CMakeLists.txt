add_executable(profile_ops profile_ops.cpp)
target_link_libraries(profile_ops PRIVATE mini_infer)
target_include_directories(profile_ops PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/benchmarks/ops)
