#include<iostream>
#include<cuda_runtime.h>
#include<vector>
#include<chrono>
#include<random>
#include<cassert>

//normal threads compute

__global__ void gemm_gpu_naive(const float* __restrict__ A,const float* __restrict__ B,float* __restrict__ C,int M,int N,int K){
    int row = threadIdx.y + blockDim.y * blockIdx.y;
    int col = threadIdx.x + blockDim.x * blockIdx.x;

    if((row < M)&&(col < N)){
        float temp = 0.0f;
        for(int i = 0;i < K;i++){
            temp += A[row * K + i] * B[i * K + col];
        }
        C[row * K + col] = temp;
    }
}

//__shared__ memory optimize
#define Tile_Size  16
__global__ void gemm_gpu_tiled(const float* __restrict__ A,const float* __restrict__ B,float* __restrict__ C,int M,int N,int K){
    //padding eliminate bank conflict
    __shared__ float As[Tile_Size][Tile_Size + 1];
    __shared__ float Bs[Tile_Size][Tile_Size + 1];
    int row = blockIdx.y * Tile_Size + threadIdx.y;
    int col = blockIdx.x * Tile_Size + threadIdx.x;

    float sum = 0.0f;
    for(int i = 0;i < K;i += Tile_Size){
        //fill As
        if((row < M) && (i + threadIdx.x) < K)
            As[threadIdx.y][threadIdx.x] = A[row * K + (i + threadIdx.x)];
        else
            As[threadIdx.y][threadIdx.x] = 0.0f;
        //fill Bs
        if((i + threadIdx.y) < K && col < K)
            Bs[threadIdx.y][threadIdx.x] = B[(i + threadIdx.y) * N + col];
        else
            Bs[threadIdx.y][threadIdx.x] = 0.0f;
        __syncthreads();

        for(int k = 0;k < Tile_Size;k++)
            sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }
    if(row < M && col < N)
        C[row * K + col] = sum;
}

class Timer{
    using Clock = std::chrono::high_resolution_clock;
    Clock::time_point start_;
public:
    void tick(){
        start_ = Clock::now();
    }
    double tock(){
        auto end = Clock::now();
        return std::chrono::duration<double,std::milli>(end - start_).count();
    }
};

#define cudaCheckErrors(msg)\
    do{\
        cudaError_t err = cudaGetLastError();\
        if(err != cudaSuccess){\
            std::cerr << "CUDA error at" <<__FILE__<<":"<<__LINE__\
                <<"-"<<cudaGetErrorString(err)<<"\n";\
            exit(1);\
        }\
    }while(0)


bool verify(const float* C_ref,const float* C_test,int size,float eps = 1e-3f){
    int mismatches = 0;
    for(int i = 0;i < size ;i++){
        if(std::abs(C_ref[i] - C_test[i] > eps)){

            if(mismatches < 5){

                std::cerr << "Mismatch at "<< i <<":"<<C_ref[i] << " vs " <<C_test[i] <<"\n";
            }
            mismatches++;
        }
    }
    if(mismatches > 0){
        std::cerr << "Total mismatches: "<< mismatches << "/" << size <<"\n";
        return false;
    }
    return true;
}

void gemm_cpu_naive(const float* A,const float *B,float *C,int M,int N,int K){
    for(int i =0;i < M ;i++){
        for(int j = 0;j < N;j++){
           float temp = 0.0f;
           for(int k = 0;k < K;k++)
                temp += A[i * K + j] * B[k * K + j];
            C[i * N + j] = temp;
        }
    }
}

int main(){
    const int M = 1024,N = 1024,K = 512;
    const int REPEAR = 10;

    std::cout << "=== GEMM: Naive vs Shared Memcpy Tiling ===\n";
    std::cout << "Matrix: " << M << "x" << N << "x" << K << "\n";

    cudaDeviceProp prop;
    cudaCheckErrors(cudaGetDeviceProperties(&prop,0));
    std::cout << "Device:  " << prop.name << "\n";
    std::cout << "Max threads per block:  " << prop.maxThreadsPerBlock << "\n";
    std::cout << "Shared memory per block:  " << prop.sharedMemPerBlock / 1024 << "KB\n\n";

    const size_t size_A = M * K * sizeof(float);
    const size_t size_B = K * N * sizeof(float);
    const size_t size_C = M * N * sizeof(float);

    std::vector<float> h_A(M * K);
    std::vector<float> h_B(K * N);
    std::vector<float> h_C_cpu(M * N);
    std::vector<float> h_C_naive(M * N);
    std::vector<float> h_C_tiled(M * N);
    
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f,1.0f);
    for(auto& x:h_A)
        x = dist(rng);
    for(auto& x:h_B)
        x = dist(rng);
    
    Timer timer;
    timer.tick();
    for(int i = 0;i < REPEAR;i++){
        gemm_cpu_naive(h_A.data(),h_B.data(),h_C_cpu.data(),M,N,K);
    }
    double cpu_time = timer.tock() / REPEAR;

    float *d_A,*d_B,*d_C_naive,*d_C_tiled;
    cudaMalloc(&d_A,size_A);
    cudaMalloc(&d_B,size_B);
    cudaMalloc(&d_C_naive,size_C);
    cudaMalloc(&d_C_tiled,size_C);
    cudaMemcpy(d_A,h_A.data(),size_A,cudaMemcpyHostToDevice);
    cudaMemcpy(d_B,h_B.data(),size_B,cudaMemcpyHostToDevice);
    
    dim3 block(Tile_Size,Tile_Size);
    dim3 grid((N + Tile_Size - 1) / Tile_Size,
              (M + Tile_Size - 1) / Tile_Size);
    
    std::cout << "Launch config: grid(" << grid.x << "," << grid.y << "), block(" << block.x << "," << block.y <<")\n";
    std::cout << "Total threads: " << grid.x * grid.y * block.x * block.y << "\n\n";

    Timer kernel_timer;

    gemm_gpu_naive<<<grid,block>>>(d_A,d_B,d_C_naive,M,N,K);
    cudaDeviceSynchronize();
    cudaCheckErrors("Kernel failure!");

    kernel_timer.tick();
    for(int i = 0;i < REPEAR;i++)
        gemm_gpu_naive<<<grid,block>>>(d_A,d_B,d_C_naive,M,N,K);
    cudaDeviceSynchronize();
    double naive_time = kernel_timer.tock() / REPEAR;
    
    cudaMemcpy(h_C_cpu.data(),d_C_naive,size_C,cudaMemcpyDeviceToHost);

    gemm_gpu_tiled<<<grid,block>>>(d_A,d_B,d_C_tiled,M,N,K);
    cudaDeviceSynchronize();

    kernel_timer.tick();
    for(int i = 0;i < REPEAR;i++){
        gemm_gpu_tiled<<<grid,block>>>(d_A,d_B,d_C_tiled,M,N,K);
    }
    cudaDeviceSynchronize();
    double tiled_time = kernel_timer.tock() / REPEAR;
    cudaMemcpy(h_C_cpu.data(),d_C_tiled,size_C,cudaMemcpyDeviceToHost);

    double ops = 2.0 * M * N * K;

    std::cout << "=== Results ( avg of " << REPEAR << "runs) ===\n";
    std::cout << "[CPU] ref " << cpu_time << "ms\n" << "ms  |  " << ops / (cpu_time * 1e6) << "GFLOPS\n";
    std::cout << "[GPU naive] ref " << naive_time << "ms\n" << "ms  |  " << ops / (naive_time * 1e6) << "GFLOPS\n";
    std::cout << "[GPU tiled] ref " << tiled_time << "ms\n" << "ms  |  " << ops / (tiled_time * 1e6) << "GFLOPS\n";
    std::cout << "[Speedup] tiled vs naive: " << naive_time / tiled_time << "x\n";


    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C_naive);
    cudaFree(d_C_tiled);
    
    
    return 0;
}