#ifndef FUNC_CUH
#define FUNC_CUH

#include<iostream>
#include<cuda_runtime.h>
#include<random>
#include<chrono>
#include<cassert>
#include<vector>
#include<cmath>
#include<cstdlib>

//check function
#define cudaCheckErrors(msg)\
    do{\
        cudaError_t err = cudaGetLastError();\
        if(err != cudaSuccess){ \
            std::cout << "CUDA Error: " << msg << " (" \
                << cudaGetErrorString(err) << " at " << __FILE__ << " : " << __LINE__ << ")\n"; \
            std::cout  << "*** FAILED - ABORTING *** \n";  \
            exit(1);\
        }\
    }while(0)



//verify function
bool verify(const float* C_ref, const float* C_test, int size, float eps = 1e-3f);

//Timer 
class Timer{
    using Clock = std::chrono::high_resolution_clock;
    Clock::time_point start_;
public:
    void tick();
    double tock();
};

//query Device
void query_Device();

//distribute memory  &&  random value
void distribute_memory(float** d_A,float** d_B,float** d_C_naive,float** d_C_tiled,
                        std::vector<float>& h_A,std::vector<float>& h_B,int M,int N,int K);

//output kernel size
void output_kernel_size(const dim3& grid,const dim3& block);

//output result
void output_result(int M,int N,int K,int REPEAT,double naive_time,double tiled_time);

//clear device malloc
void clear_device(float *d_A,float *d_B,float *d_C_naive,float *d_C_tiled);

void gemm_cpu_ref(const float *A,const float *B,float *C,int M,int N,int K);
#endif