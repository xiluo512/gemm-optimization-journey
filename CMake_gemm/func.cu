#include "func.cuh"
#include "kernel.cuh"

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


void query_Device(){
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop,0);
    cudaCheckErrors("Query device failure! ");

    std::cout << "Device:  " << prop.name << "\n";
    std::cout << "Max threads per block:  " << prop.maxThreadsPerBlock << "\n";
    std::cout << "Shared memory per block:  " << prop.sharedMemPerBlock  / 1024<< "  KB\n\n";
}

void distribute_memory(float** d_A,float** d_B,float** d_C_naive,float** d_C_tiled,float** d_C_cublas,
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
    cudaMalloc(d_C_cublas,size_C);
    cudaCheckErrors("cudaMalloc failure! ");

    cudaMemcpy(*d_A,h_A.data(),size_A,cudaMemcpyHostToDevice);
    cudaMemcpy(*d_B,h_B.data(),size_B,cudaMemcpyHostToDevice);
    cudaCheckErrors("cudaMemcoy failure! ");
}


void clear_device(float *d_A,float *d_B,float *d_C_naive,float *d_C_tiled,float *d_C_cublas){
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C_naive);
    cudaFree(d_C_tiled);
    cudaFree(d_C_cublas);
}


void Analysis(double naive_time,double tiled_time,int M,int N,int K,int tile_size){
    std::cout << "\n === Memory Access Ananlysis ===\n";

    int memoryClockRate = 0;
    int memoryBusWidth = 0;
    cudaDeviceGetAttribute(&memoryClockRate,cudaDevAttrMemoryClockRate,0);
    cudaDeviceGetAttribute(&memoryBusWidth,cudaDevAttrGlobalMemoryBusWidth,0);
    double bw = 2.0 * memoryClockRate * 1e3 * (memoryBusWidth / 8);

    double bytes_per_elem_tiled = (2.0 * TILE_SIZE * TILE_SIZE * sizeof(float) * (K / TILE_SIZE)) / (TILE_SIZE * TILE_SIZE);

    double bytes_naive = 2.0 * K * sizeof(float);
    double bytes_tiled = 2.0 * (K / TILE_SIZE) * sizeof(float);
    double reduction = bytes_naive / bytes_tiled;

    std::cout << "Global memory reads per output element:\n";
    std::cout << "  Naive: " << bytes_naive << " bytes  (2K floats)\n";
    std::cout << "  Tiled: " << bytes_tiled << " bytes  (2K/16 floats)\n";
    std::cout << "  Reduction: " << reduction << "x\n";

    double total_bytes_naive = bytes_naive * M * N;
    double total_bytes_tiled = bytes_tiled * M * N;
    double achieved_bw_naive = total_bytes_naive / (naive_time * 1e-3) / 1e9;   // GB/s
    double achieved_bw_tiled = total_bytes_tiled / (tiled_time * 1e-3) / 1e9;

    std::cout << "\nAchieved memory bandwidth:\n";
    std::cout << "  Naive: " << achieved_bw_naive << " GB/s  ("
              << 100.0 * achieved_bw_naive / (bw / 1e9) << "% of peak)\n";
    std::cout << "  Tiled: " << achieved_bw_tiled << " GB/s  ("
              << 100.0 * achieved_bw_tiled / (bw / 1e9) << "% of peak)\n";
    std::cout << "  Peak:  " << bw / 1e9 << " GB/s\n";
}

double cudaBLAS(int REPEAT,int M,int N,int K,float *d_A,float *d_B,float* d_C_cublas,std::vector<float>& h_C_cublas){
    cublasHandle_t handle;
    cublasCreate(&handle);

    float alpha = 1.0f,beta = 0.0f;
    cudaEvent_t start,end;
    cudaEventCreate(&start);
    cudaEventCreate(&end);
    cublasSgemm(handle,CUBLAS_OP_N,CUBLAS_OP_N,N,M,K,&alpha,d_B,N,d_A,K,&beta,d_C_cublas,N);
    cudaDeviceSynchronize();

    cudaEventRecord(start,0);
    for(int i = 0;i < REPEAT;i++)
        cublasSgemm(handle,CUBLAS_OP_N,CUBLAS_OP_N,N,M,K,&alpha,d_B,N,d_A,K,&beta,d_C_cublas,N);
    cudaEventRecord(end,0);
    cudaEventSynchronize(end);

    float elapsed_ms;
    cudaEventElapsedTime(&elapsed_ms,start,end);
    cudaMemcpy(h_C_cublas.data(),d_C_cublas,M * N * sizeof(float),cudaMemcpyDeviceToHost);
    cudaEventDestroy(start);
    cudaEventDestroy(end);
    cublasDestroy(handle);
    return elapsed_ms / REPEAT;
}

double Event_clock(KernelType type,dim3 grid,dim3 block,int REPEAT,
    const float* __restrict__ d_A,const float* __restrict__ d_B,float* __restrict__ d_C,int M,int N,int K){
    cudaEvent_t start,end;
    cudaEventCreate(&start);
    cudaEventCreate(&end);
    
    auto launch = [&](){
        switch(type){
            case K_NAIVE:
                gemm_gpu_naive<<<grid,block>>>(d_A,d_B,d_C,M,N,K);
                break;
            case K_TILED:
                gemm_gpu_tiled<<<grid,block>>>(d_A,d_B,d_C,M,N,K);
                break;
        }
    };

    launch();
    cudaDeviceSynchronize();
    cudaCheckErrors("Kernel launch failure ! ");

    cudaEventRecord(start,0);
    for(int i = 0;i < REPEAT;i++)
        launch();
    cudaEventRecord(end,0);
    cudaEventSynchronize(end);
    float elapsed_ms;
    cudaEventElapsedTime(&elapsed_ms,start,end);
    cudaEventDestroy(start);
    cudaEventDestroy(end);

    return elapsed_ms / REPEAT;
}
