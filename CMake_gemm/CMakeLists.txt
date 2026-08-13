cmake_minimum_required(VERSION 3.18)
project(cuda_gemm LANGUAGES CXX CUDA)

set(CMAKE_CUDA_ARCHITECTURES 86)

add_executable(gemm main.cu func.cu kernel.cu output.cu)
target_link_libraries(gemm PRIVATE cublas)