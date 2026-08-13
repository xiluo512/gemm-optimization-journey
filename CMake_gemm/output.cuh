#ifndef OUTPUT_CUH
#define OUTPUT_CUH
#include"func.cuh"

void output_kernel_size(const dim3& grid,const dim3& block);


void output_result(double cublas_time,int M,int N,int K,int REPEAT,double naive_time,double tiled_time);


#endif