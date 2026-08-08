#include "func.cuh"
#include "kernel.cuh"
#include<iostream>
#include<vector>


int main(){
    const int M = 1024,N = 1024,K = 512;
    const int REPEAT = 10;

    std::cout << "=== GEMM: Naive vs Shared Memory Tiling ===\n";
    std::cout << "Matrix: " << M << "x" << N << "x" << K << "\n";

    query_Device();
    
    std::vector<float> h_A(M * K),h_B(K * N);
    std::vector<float> h_C_cpu(M * N),h_C_naive(M * N),h_C_tiled(M * N);

    float *d_A,*d_B,*d_C_naive,*d_C_tiled;
    distribute_memory(&d_A,&d_B,&d_C_naive,&d_C_tiled,h_A,h_B,M,N,K);

    dim3 block(TILE_SIZE,TILE_SIZE);
    dim3 grid((N + TILE_SIZE - 1) / TILE_SIZE,
              (M + TILE_SIZE - 1) / TILE_SIZE);
    output_kernel_size(grid,block);

    gemm_gpu_naive<<<grid,block>>>(d_A,d_B,d_C_naive,M,N,K);
    cudaDeviceSynchronize();
    cudaCheckErrors("Naive_Kernel start failure ! ");

    Timer kernel_timer;
    kernel_timer.tick();
    for(int r = 0;r < REPEAT;r++)
        gemm_gpu_naive<<<grid,block>>>(d_A,d_B,d_C_naive,M,N,K);
    cudaDeviceSynchronize();
    double naive_time = kernel_timer.tock() / REPEAT;
    cudaMemcpy(h_C_naive.data(),d_C_naive,M * N * sizeof(float),cudaMemcpyDeviceToHost);

    gemm_gpu_tiled<<<grid,block>>>(d_A,d_B,d_C_tiled,M,N,K);
    cudaDeviceSynchronize();
    cudaCheckErrors("Tiled_Kernel start failure !");

    kernel_timer.tick();
    for(int r = 0;r < REPEAT;r++)
        gemm_gpu_tiled<<<grid,block>>>(d_A,d_B,d_C_tiled,M,N,K);
    cudaDeviceSynchronize();
    double tiled_time = kernel_timer.tock() / REPEAT;
    cudaMemcpy(h_C_tiled.data(),d_C_tiled,M * N * sizeof(float),cudaMemcpyDeviceToHost);

    output_result(M,N,K,REPEAT,naive_time,tiled_time);
    
    gemm_cpu_ref(h_A.data(),h_B.data(),h_C_cpu.data(),M,N,K);
    std::cout << "[Verify] naive: " << (verify(h_C_cpu.data(),h_C_naive.data(),M*N) ? "PASS":"FALL")
                << " , tiled: " << (verify(h_C_cpu.data(),h_C_tiled.data(),M*N) ? "PASS":"FALL") << "\n";
    clear_device(d_A,d_B,d_C_naive,d_C_tiled);
    return 0;
}