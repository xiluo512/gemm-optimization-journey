#include "func.cuh"

bool verify(const float* C_ref, const float* C_test, int size, float eps){
    int mismatches = 0;
    for (int i = 0; i < size; i++) {
        if (std::abs(C_ref[i] - C_test[i]) > eps) {
            if (mismatches < 5) {
                std::cerr << "Mismatch at " << i << ": "
                          << C_ref[i] << " vs " << C_test[i] << "\n";
            }
            mismatches++;
        }
    }
    if (mismatches > 0) {
        std::cerr << "Total mismatches: " << mismatches << " / " << size << "\n";
        return false;
    }
    return true;
}

void Timer::tick(){
    start_ = Clock::now();
}

double Timer::tock(){
    auto end = Clock::now();
    return std::chrono::duration<double,std::milli>(end - start_).count();
}

void query_Device(){
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop,0);
    cudaCheckErrors("Query device failure! ");

    std::cout << "Device:  " << prop.name << "\n";
    std::cout << "Max threads per block:  " << prop.maxThreadsPerBlock << "\n";
    std::cout << "Shared memory per block:  " << prop.sharedMemPerBlock  / 1024<< "  KB\n\n";
}

void distribute_memory(float** d_A,float** d_B,float** d_C_naive,float** d_C_tiled,
                        std::vector<float>& h_A,std::vector<float>& h_B,int M,int N,int K){
    size_t size_A = M * K * sizeof(float);
    size_t size_B = K * N * sizeof(float);
    size_t size_C = M * N * sizeof(float);
    
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f,1.0f);
    for (auto& v : h_A)
        v = dist(rng);
    for (auto& v : h_B)
        v = dist(rng);

    cudaMalloc(d_A,size_A);
    cudaMalloc(d_B,size_B);
    cudaMalloc(d_C_naive,size_C);
    cudaMalloc(d_C_tiled,size_C);
    cudaCheckErrors("cudaMalloc failure! ");

    cudaMemcpy(*d_A,h_A.data(),size_A,cudaMemcpyHostToDevice);
    cudaMemcpy(*d_B,h_B.data(),size_B,cudaMemcpyHostToDevice);
    cudaCheckErrors("cudaMemcoy failure! ");
}

void output_kernel_size(const dim3& grid,const dim3& block){
    std::cout << "Launch config: grid(" << grid.x << "," << grid.y
              << "), block(" << block.x << "," << block.y << ")\n";
    std::cout << "Total threads: " << grid.x * grid.y * block.x * block.y << "\n\n";
}

void output_result(int M,int N,int K,int REPEAT,double naive_time,double tiled_time){
    double ops = 2.0 * M * N * K;  

    std::cout << "=== Results (avg of " << REPEAT << " runs) ===\n";
    
    std::cout << "[GPU naive]  " << naive_time << " ms  |  "
              << ops / (naive_time * 1e6) << " GFLOPS\n";
    std::cout << "[GPU tiled]  " << tiled_time << " ms  |  "
              << ops / (tiled_time * 1e6) << " GFLOPS\n\n";

    std::cout << "[Speedup] tiled vs naive: " << naive_time / tiled_time << "x\n";

}

void clear_device(float *d_A,float *d_B,float *d_C_naive,float *d_C_tiled){
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C_naive);
    cudaFree(d_C_tiled);
}

void gemm_cpu_ref(const float *A,const float *B,float *C,int M,int N,int K){
    for(int i = 0;i < M;i++){
        for(int j = 0;j < N;j++){
            float sum = 0.0f;
            for(int k = 0;k < K;k++)
                sum += A[i * K + k] * B[k * N + j];
            C[i * N + j] = sum;
        }
    }
}