#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <cassert>
#include <cuda_runtime.h>

// ============================================================
// 1. CPU 上的 naive 矩阵乘法（作为 baseline）
//    C = A × B，A 是 M×K，B 是 K×N，C 是 M×N
// ============================================================
void gemm_cpu_naive(
    const float* A, const float* B, float* C,
    int M, int N, int K
) {
for (int i = 0; i < M; i++) {
    for (int j = 0; j < N; j++) {      // ← j 在中间
        float sum = 0.0f;
        for (int k = 0; k < K; k++) {
            sum += A[i * K + k] * B[k * N + j];
        }
        C[i * N + j] = sum;
    }
}
}

// ============================================================
// 2. GPU 上的 naive 矩阵乘法（第1版，每个线程算一个元素）
// ============================================================
__global__ void gemm_gpu_naive(
    const float* A, const float* B, float* C,
    int M, int N, int K
) {
    // 这个线程负责计算 C 的第 row 行、第 col 列
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; k++) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

// ============================================================
// 3. 简单的计时工具
// ============================================================
class Timer {
    using Clock = std::chrono::high_resolution_clock;
    Clock::time_point start_;
public:
    void tick()  { start_ = Clock::now(); }
    double tock() {
        auto end = Clock::now();
        return std::chrono::duration<double, std::milli>(end - start_).count();
    }
};

// ============================================================
// 4. 验证结果是否正确
// ============================================================
bool verify(const float* C_cpu, const float* C_gpu, int size, float eps = 1e-3f) {
    for (int i = 0; i < size; i++) {
        if (std::abs(C_cpu[i] - C_gpu[i]) > eps) {
            std::cerr << "Mismatch at " << i << ": "
                      << C_cpu[i] << " vs " << C_gpu[i] << "\n";
            return false;
        }
    }
    return true;
}

// ============================================================
// 5. 主函数
// ============================================================
int main() {
    // —— 可调参数 ——
    const int M = 1024, N = 1024, K = 1024;  // 矩阵尺寸
    const int REPEAT = 10;                     // 跑几次取平均
    // ——————————————

    const size_t size_A = M * K * sizeof(float);
    const size_t size_B = K * N * sizeof(float);
    const size_t size_C = M * N * sizeof(float);

    // 在 CPU 上分配并随机初始化矩阵
    std::vector<float> h_A(M * K);
    std::vector<float> h_B(K * N);
    std::vector<float> h_C_cpu(M * N);
    std::vector<float> h_C_gpu(M * N);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& v : h_A) v = dist(rng);
    for (auto& v : h_B) v = dist(rng);

    // —— CPU 基准测试 ——
    Timer timer;
    timer.tick();
    for (int r = 0; r < REPEAT; r++) {
        gemm_cpu_naive(h_A.data(), h_B.data(), h_C_cpu.data(), M, N, K);
    }
    double cpu_time = timer.tock() / REPEAT;
    std::cout << "[CPU naive]  avg time: " << cpu_time << " ms\n";

    // —— GPU 准备 ——
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, size_A);
    cudaMalloc(&d_B, size_B);
    cudaMalloc(&d_C, size_C);
    cudaMemcpy(d_A, h_A.data(), size_A, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B.data(), size_B, cudaMemcpyHostToDevice);

    // launch config
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (M + 15) / 16);

    // 预热一次（GPU 启动有冷开销）
    gemm_gpu_naive<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    cudaDeviceSynchronize();

    // —— GPU 基准测试 ——
    timer.tick();
    for (int r = 0; r < REPEAT; r++) {
        gemm_gpu_naive<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    }
    cudaDeviceSynchronize();
    double gpu_time = timer.tock() / REPEAT;

    // 拿回结果
    cudaMemcpy(h_C_gpu.data(), d_C, size_C, cudaMemcpyDeviceToHost);

// === 插入开始 ===
// 检查到目前为止的所有 CUDA 错误
cudaError_t err = cudaGetLastError();
if (err != cudaSuccess) {
    std::cerr << "CUDA error before kernel: " << cudaGetErrorString(err) << "\n";
    return 1;
}

// 检查设备属性，确认 grid/block 配置合法
cudaDeviceProp prop;
cudaGetDeviceProperties(&prop, 0);
std::cout << "[Device]     " << prop.name << "\n";
std::cout << "[Max grid]   (" << prop.maxGridSize[0] << ", "
          << prop.maxGridSize[1] << ", " << prop.maxGridSize[2] << ")\n";
// === 插入结束 ===

// 预热...
gemm_gpu_naive<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
err = cudaDeviceSynchronize();  // 改：同步后立即检查错误
if (err != cudaSuccess) {
    std::cerr << "CUDA error in warmup: " << cudaGetErrorString(err) << "\n";
    return 1;
}

    // —— 输出 ——
    std::cout << "[GPU naive]  avg time: " << gpu_time << " ms\n";
    std::cout << "[Speedup]    GPU vs CPU: " << cpu_time / gpu_time << "x\n";

    if (verify(h_C_cpu.data(), h_C_gpu.data(), M * N)) {
        std::cout << "[Verify]     PASS\n";
    } else {
        std::cout << "[Verify]     FAIL\n";
    }

    // 计算 GFLOPS（朴素估计：2 * M*N*K 次浮点运算）
    double gflops = (2.0 * M * N * K) / (gpu_time * 1e6);
    std::cout << "[GFLOPS]     " << gflops << "\n";

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    return 0;
}
