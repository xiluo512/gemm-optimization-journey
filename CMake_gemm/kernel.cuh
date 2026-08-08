#ifndef KERNEL_CUH
#define KERNEL_CUH

#define TILE_SIZE 16
//naive--function    
__global__ void gemm_gpu_naive(const float* __restrict__ A,const float* __restrict__ B,float* __restrict__ C,int M,int N,int K);

//tiled--function
__global__ void gemm_gpu_tiled(const float* __restrict__ A,const float* __restrict__ B,float* __restrict__ C,int M,int N,int K);

#endif KERNEL_CUH