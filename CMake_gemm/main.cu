#include "func.cuh"
#include "output.cuh"
#include "kernel.cuh"
#include<iostream>
#include<vector>


int main(){
    const int M = 4096,N = 4096,K = 4096;
    const int REPEAT = 10;

    std::cout << "=== GEMM: Naive vs Shared Memory Tiling ===\n";
    std::cout << "Matrix: " << M << "x" << N << "x" << K << "\n";

    query_Device();
    
    std::vector<float> h_A(M * K),h_B(K * N);
    std::vector<float> h_C_cublas(M * N),h_C_naive(M * N),h_C_tiled(M * N);

    float *d_A,*d_B,*d_C_naive,*d_C_tiled,*d_C_cublas;
    distribute_memory(&d_A,&d_B,&d_C_naive,&d_C_tiled,&d_C_cublas,h_A,h_B,M,N,K);

    dim3 block(16,16);
    dim3 grid((N + block.x - 1) / block.x,
              (M + block.y - 1) / block.y);
    output_kernel_size(grid,block);

    
    double naive_time = Event_clock(K_NAIVE,grid,block,REPEAT,d_A,d_B,d_C_naive,M,N,K);
    cudaMemcpy(h_C_naive.data(),d_C_naive,M * N * sizeof(float),cudaMemcpyDeviceToHost);

    double tiled_time = Event_clock(K_TILED,grid,block,REPEAT,d_A,d_B,d_C_tiled,M,N,K);
    cudaMemcpy(h_C_tiled.data(),d_C_tiled,M * N * sizeof(float),cudaMemcpyDeviceToHost);

    double cublas_time = cudaBLAS (REPEAT,M,N,K,d_A,d_B,d_C_cublas,h_C_cublas);

    std::cout << "[Verify naive vs cublas] \n";
    verify(h_C_naive.data(),h_C_cublas.data(),M * N,1e-3f) ? std::cout << "PASS\n" : std::cout << "FALL\n";
    std::cout << "[Verify tiled vs cublas] \n";
    verify(h_C_tiled.data(),h_C_cublas.data(),M * N,1e-3f) ? std::cout << "PASS\n" : std::cout << "FALL\n";
    
    output_result(cublas_time,M,N,K,REPEAT,naive_time,tiled_time);
    
    Analysis(naive_time,tiled_time,M,N,K,TILE_SIZE);

    clear_device(d_A,d_B,d_C_naive,d_C_tiled,d_C_cublas);
    return 0;
}