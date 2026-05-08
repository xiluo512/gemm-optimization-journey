cmake_minimum_required(VERSION 3.18)
project(gemm-journey LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 开启优化
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -DNDEBUG")
set(CMAKE_CUDA_FLAGS_RELEASE "-O3")

# 可执行文件
add_executable(gemm_naive src/naive_gemm.cu)

