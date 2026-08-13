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
#include<cublas_v2.h>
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


//query Device
void query_Device();

//distribute memory  &&  random value
void distribute_memory(float** d_A,float** d_B,float** d_C_naive,float** d_C_tiled,float**d_C_cublas,
                        std::vector<float>& h_A,std::vector<float>& h_B,int M,int N,int K);

//output kernel size
void output_kernel_size(const dim3& grid,const dim3& block);

//output result
void output_result(int M,int N,int K,int REPEAT,double naive_time,double tiled_time);

//clear device malloc
void clear_device(float *d_A,float *d_B,float *d_C_naive,float *d_C_tiled,float* d_C_cublas);

void Analysis(double naive_time,double tiled_time,int M,int N,int K,int TILE_SIZE);

double cudaBLAS(int REPEAT,int M,int N,int K,float *d_A,float *d_B,float* d_C_cublas,std::vector<float>& h_C_cublas);

enum KernelType {K_NAIVE, K_TILED};
double Event_clock(KernelType type,dim3 grid,dim3 block,int REPEAT,const float* __restrict__ d_A,const float* __restrict__ d_B,float* __restrict__ d_C,int M,int N,int K);

#endif