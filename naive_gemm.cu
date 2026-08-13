#include<iostream>
#include<vector>
#include<chrono>
#include<random>
#include<cassert>
#include<cuda_runtime.h>


void gemm_cpu_naive(const float *A,const float *B,float *C,int M,int N,int K){
    for(int i =0;i < M;i++){
        for(int j = 0;j < N;j++){
            float temp = 0.0f;
            for(int k = 0;k < K;k++)
                temp += A[i * K + k] * B[k * N + j];
            C[i * N + j] = temp;
        }
    }
}
__global__ void gemm_gpu_naive(const float *A,const float *B,float *C,int M,int K,int N){
    int row = threadIdx.y + blockDim.y * blockIdx.y;
    int col = threadIdx.x + blockDim.x * blockIdx.x;

    if((row < M) && (col < N)){
        float temp = 0.0f;
        for(int i = 0;i < K;i++){
            temp += A[row * K + i] * B[i * K + col];
        }
        C[row * K + col] = temp;
    }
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

bool verify(const float *C_cpu,const float *C_gpu,int size,float eps = 1e-3f){
    for(int i = 0;i < size;i++){
        if(std::abs(C_cpu[i] - C_gpu[i] > eps)){
            std::cerr <<"Mismatch at"<<i<<":"
                <<C_cpu[i] << "vs"<<C_gpu[i] <<"\n";
            return false;
        }
    }
    return true;
}

int main(){

    const int M = 1024, N = 1024, K = 512;
    const int REPEAR = 10;

    const size_t size_A = M * K * sizeof(float);
    const size_t size_B = K * N * sizeof(float);
    const size_t size_C = M * N * sizeof(float);

    std::vector<float> h_A(M*K);
    std::vector<float> h_B(K*N);
    std::vector<float> h_C_cpu(M*N);
    std::vector<float> h_C_gpu(M*N);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f,1.0f);
    for(auto& v:h_A) 
        v = dist(rng);
    for(auto& v:h_B) 
        v = dist(rng);
    
    Timer timer;
    timer.tick();
    for(int r = 0;r < REPEAR;r++){
        gemm_cpu_naive(h_A.data(),h_B.data(),h_C_cpu.data(),M,N,K);
    }
    double cpu_time = timer.tock() / REPEAR;
    std::cout<<"[CPU naive]  avg time:"<<cpu_time<<" ms\n";

    float *d_A,*d_B,*d_C;
    cudaMalloc(&d_A,size_A);
    cudaMalloc(&d_B,size_B);
    cudaMalloc(&d_C,size_C);
    cudaMemcpy(d_A,h_A.data(),size_A,cudaMemcpyHostToDevice);
    cudaMemcpy(d_B,h_B.data(),size_B,cudaMemcpyHostToDevice);

    dim3 block(16,16);
    dim3 grid((N + 15) / 16,(M + 15) / 16);

    gemm_gpu_naive<<<grid,block>>>(d_A,d_B,d_C,M,N,K);
    cudaDeviceSynchronize();

    timer.tick();
    for(int r = 0;r < REPEAR;r++){
        gemm_gpu_naive<<<grid,block>>>(d_A,d_B,d_C,M,N,K);
    }
    cudaDeviceSynchronize();
    double gpu_time = timer.tock() / REPEAR;

    cudaMemcpy(h_C_gpu.data(),d_C,size_C,cudaMemcpyDeviceToHost);
    
    cudaError_t err = cudaGetLastError();
    if(err != cudaSuccess()){
        std::cout << "CUDA error before kernel:"<<cudaGetErrorString(err) <<"\n";
        return 1;
    }

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop,0);
    std::cout<<"[Device]    "<<prop.name<<"\n";
    std::cout<<"[Max Grid]   ("<<prop.maxGridSize[0]<<"," <<prop.maxGridSize[1] <<" ," <<prop.maxGridSize[2] <<" )"<<"\n";

    std::cout <<"[GPU naive] avg time:"<<gpu_time<<"ms\n";
    std::cout << "[Speedup]   GPU VS CPU:"<<cpu_time / gpu_time <<"x\n";
    
    if(verify(h_C_cpu.data(),h_C_gpu.data(),M * N)){
        std::cout << "[Verify]   PASS\n";
    }
    else{
        std::cout <<"[Verify]    FALL\n";
    }


    double gflops = (2.0 * M * N * K) / (gpu_time * 1e6);
    std::cout<<"[GFLOPS]       "<<gflops<<"\n";
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    return 0;
}