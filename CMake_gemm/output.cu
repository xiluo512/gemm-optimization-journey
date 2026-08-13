#include "func.cuh"
#include "output.cuh"

void output_kernel_size(const dim3& grid,const dim3& block){
    std::cout << "Launch config: grid(" << grid.x << "," << grid.y
              << "), block(" << block.x << "," << block.y << ")\n";
    std::cout << "Total threads: " << grid.x * grid.y * block.x * block.y << "\n\n";
}

void output_result(double cublas_time,int M,int N,int K,int REPEAT,double naive_time,double tiled_time){
    double ops = 2.0 * M * N * K;  

    std::cout << "=== Results (avg of " << REPEAT << " runs) ===\n";

    std::cout << "[GPU naive]  " << naive_time << " ms  |  "
              << ops / (naive_time * 1e6) << " GFLOPS\n";
    std::cout << "[GPU tiled]  " << tiled_time << " ms  |  "
              << ops / (tiled_time * 1e6) << " GFLOPS\n";
    std::cout << "[cuBLAS]  " << cublas_time << " ms  |  "
              << ops / (cublas_time * 1e6) << " GFLOPS\n\n";
    std::cout << "[Speedup] tiled vs naive: " << naive_time / tiled_time << "x\n";
    std::cout << "[Speedup] cuBLAS vs tiled: " << tiled_time / cublas_time << "x\n";
}