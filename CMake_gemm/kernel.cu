#include "kernel.cuh"
//naive--function
__global__ void gemm_gpu_naive(const float* __restrict__ A,const float* __restrict__ B,float* __restrict__ C,int M,int N,int K){
    int row = threadIdx.y + blockDim.y * blockIdx.y;
    int col = threadIdx.x + blockDim.x * blockIdx.x;

    if((row < M) && (col < N)){
        float sum = 0.0f;
        for(int i = 0;i < K;i++)
            sum += A[row * K + i] * B[i * N + col];
        C[row * N + col] = sum;    
    }
}

//tiled--function
__global__ void gemm_gpu_tiled(const float* __restrict__ A,const float* __restrict__ B,float* __restrict__ C,int M,int N,int K){
    __shared__ float As[TILE_SIZE][TILE_SIZE + 1];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE + 1];

    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;

    float sum = 0.0f;

    for(int tile_offset = 0;tile_offset < K;tile_offset += TILE_SIZE){
        if((row < M) && (tile_offset + threadIdx.x) < K)
            As[threadIdx.y][threadIdx.x] = A[row * K + (tile_offset + threadIdx.x)];
        else
           As[threadIdx.y][threadIdx.x] = 0.0f;
        if((col < N) && (tile_offset + threadIdx.y < K))
            Bs[threadIdx.y][threadIdx.x] = B[(tile_offset + threadIdx.y) * N + col];
        else
            Bs[threadIdx.y][threadIdx.x] = 0.0f;
        __syncthreads();

        for(int i = 0;i < TILE_SIZE;i++)
            sum += As[threadIdx.y][i] * Bs[i][threadIdx.x];
        __syncthreads();
    }
    if((row < M) && (col < N))
        C[row * N + col] = sum;
}