#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <cassert>
#include <cuda_runtime.h>

// ============================================================
// v1: GPU naive GEMM（每个线程算一个 C 元素，纯全局内存）
// ============================================================
__global__ void gemm_gpu_naive(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K)
{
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
// v2: GPU shared memory tiling GEMM
//     把 A 和 B 的 tile 搬进 __shared__ 内存，减少全局内存访问
//     全局内存读取量降低为原来的 1/TILE_SIZE
// ============================================================
#define TILE_SIZE 32

__global__ void gemm_gpu_tiled(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K)
{
    // +1 padding 消除 bank conflict：
    //   不加 padding 时，同一列不同行的元素落在同一个 bank，
    //   同一 warp 内不同 threadIdx.y 的线程访问 Bs[k][threadIdx.x] 会冲突
    __shared__ float As[TILE_SIZE][TILE_SIZE + 1];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE + 1];

    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;

    float sum = 0.0f;

    // 沿 K 方向滑动 tile
    for (int t = 0; t < K; t += TILE_SIZE) {
        // --- 协作加载：每个线程搬一个元素 ---
        // 加载 A 的 tile: 形状 [TILE_SIZE × TILE_SIZE]
        //   thread (ty, tx) 加载 A[row][t + tx]
        if (row < M && (t + threadIdx.x) < K)
            As[threadIdx.y][threadIdx.x] = A[row * K + (t + threadIdx.x)];
        else
            As[threadIdx.y][threadIdx.x] = 0.0f;

        // 加载 B 的 tile: 形状 [TILE_SIZE × TILE_SIZE]
        //   thread (ty, tx) 加载 B[t + ty][col]
        if ((t + threadIdx.y) < K && col < N)
            Bs[threadIdx.y][threadIdx.x] = B[(t + threadIdx.y) * N + col];
        else
            Bs[threadIdx.y][threadIdx.x] = 0.0f;

        __syncthreads();  // 确保整个 block 的 tile 都加载完毕

        // --- 用共享内存做部分点积 ---
        // 每个线程沿 K 方向累加
        for (int k = 0; k < TILE_SIZE; k++) {
            sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }

        __syncthreads();  // 防止下一轮加载覆盖正在使用的 tile
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

// ============================================================
// 计时工具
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
// 检查 CUDA 错误
// ============================================================
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ \
                      << " - " << cudaGetErrorString(err) << "\n"; \
            exit(1); \
        } \
    } while (0)

// ============================================================
// 验证结果
// ============================================================
bool verify(const float* C_ref, const float* C_test, int size, float eps = 1e-3f) {
    int mismatches = 0;
    for (int i = 0; i < size; i++) {
        if (std::abs(C_ref[i] - C_test[i]) > eps) {
            if (mismatches < 5) {  // 只打印前 5 个不匹配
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

// ============================================================
// CPU 参考实现（i→j→k 循环序）
// ============================================================
void gemm_cpu_ref(
    const float* A, const float* B, float* C,
    int M, int N, int K)
{
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

// ============================================================
// 主函数
// ============================================================
int main() {
    // —— 可调参数 ——
    const int M = 2048, N = 2048, K = 1024;
    const int REPEAT = 10;
    // ——————————————

    std::cout << "=== GEMM: Naive vs Shared Memory Tiling ===\n";
    std::cout << "Matrix: " << M << "x" << N << "x" << K << "\n";

    // 查询设备属性
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "Device:  " << prop.name << "\n";
    std::cout << "Max threads per block: " << prop.maxThreadsPerBlock << "\n";
    std::cout << "Shared memory per block: " << prop.sharedMemPerBlock / 1024 << " KB\n\n";

    // —— 分配主机内存 ——
    const size_t size_A = M * K * sizeof(float);
    const size_t size_B = K * N * sizeof(float);
    const size_t size_C = M * N * sizeof(float);

    std::vector<float> h_A(M * K);
    std::vector<float> h_B(K * N);
    std::vector<float> h_C_cpu(M * N);
    std::vector<float> h_C_naive(M * N);
    std::vector<float> h_C_tiled(M * N);

    // 随机初始化
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& v : h_A) v = dist(rng);
    for (auto& v : h_B) v = dist(rng);

/*    // —— CPU 参考 ——
    Timer timer;
    timer.tick();
    for (int r = 0; r < REPEAT; r++) {
        gemm_cpu_ref(h_A.data(), h_B.data(), h_C_cpu.data(), M, N, K);
    }
    double cpu_time = timer.tock() / REPEAT;
*/
    // —— GPU 内存分配 ——
    float *d_A, *d_B, *d_C_naive, *d_C_tiled;
    CUDA_CHECK(cudaMalloc(&d_A, size_A));
    CUDA_CHECK(cudaMalloc(&d_B, size_B));
    CUDA_CHECK(cudaMalloc(&d_C_naive, size_C));
    CUDA_CHECK(cudaMalloc(&d_C_tiled, size_C));
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), size_A, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), size_B, cudaMemcpyHostToDevice));

    // launch config（两个 kernel 用同一个 grid/block 配置）
    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid((N + TILE_SIZE - 1) / TILE_SIZE,
              (M + TILE_SIZE - 1) / TILE_SIZE);

    std::cout << "Launch config: grid(" << grid.x << "," << grid.y
              << "), block(" << block.x << "," << block.y << ")\n";
    std::cout << "Total threads: " << grid.x * grid.y * block.x * block.y << "\n\n";

    Timer kernel_timer;

    // ================================================================
    // Benchmark: Naive GPU
    // ================================================================
    // 预热
    gemm_gpu_naive<<<grid, block>>>(d_A, d_B, d_C_naive, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());

    kernel_timer.tick();
    for (int r = 0; r < REPEAT; r++) {
        gemm_gpu_naive<<<grid, block>>>(d_A, d_B, d_C_naive, M, N, K);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    double naive_time = kernel_timer.tock() / REPEAT;
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(h_C_naive.data(), d_C_naive, size_C, cudaMemcpyDeviceToHost));

    // ================================================================
    // Benchmark: Tiled GPU
    // ================================================================
    // 预热
    gemm_gpu_tiled<<<grid, block>>>(d_A, d_B, d_C_tiled, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());

    kernel_timer.tick();
    for (int r = 0; r < REPEAT; r++) {
        gemm_gpu_tiled<<<grid, block>>>(d_A, d_B, d_C_tiled, M, N, K);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    double tiled_time = kernel_timer.tock() / REPEAT;
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(h_C_tiled.data(), d_C_tiled, size_C, cudaMemcpyDeviceToHost));

    // ================================================================
    // 结果输出
    // ================================================================
    double ops = 2.0 * M * N * K;  // 一次乘加 = 2 FLOP

    std::cout << "=== Results (avg of " << REPEAT << " runs) ===\n";
    
    std::cout << "[GPU naive]  " << naive_time << " ms  |  "
              << ops / (naive_time * 1e6) << " GFLOPS\n";
    std::cout << "[GPU tiled]  " << tiled_time << " ms  |  "
              << ops / (tiled_time * 1e6) << " GFLOPS\n\n";

    std::cout << "[Speedup] tiled vs naive: " << naive_time / tiled_time << "x\n";

    // 验证
    bool naive_ok = verify(h_C_cpu.data(), h_C_naive.data(), M * N);
    bool tiled_ok = verify(h_C_cpu.data(), h_C_tiled.data(), M * N);
    std::cout << "[Verify]    naive: " << (naive_ok ? "PASS" : "FAIL")
              << ", tiled: " << (tiled_ok ? "PASS" : "FAIL") << "\n";

    // 理论分析
    std::cout << "\n=== Memory Access Analysis ===\n";
    // memory bandwidth = 2 * clock(MHz) * bus_width(bytes)
    int memoryClockRate = 0;
    int memoryBusWidth = 0;
    cudaDeviceGetAttribute(&memoryClockRate,cudaDevAttrMemoryClockRate,0);
    cudaDeviceGetAttribute(&memoryBusWidth,cudaDevAttrGlobalMemoryBusWidth,0);
    double bw = 2.0 * memoryClockRate * 1e3 * (memoryBusWidth / 8);  // bytes/sec
    // Tiled 版本：每个 block 处理 TILE^2 个 C 元素，每 tile 读 2*TILE^2 个 float
    // 总共 K/TILE 个 tile 步
    double bytes_per_elem_tiled = (2.0 * TILE_SIZE * TILE_SIZE * sizeof(float) * (K / TILE_SIZE))
                                  / (TILE_SIZE * TILE_SIZE);
    // 实际上是 2 * K * sizeof(float) per C element... wait, that's not reduced?
    // Let me think again:
    // Per C element: we load K/TILE tiles per K-dimension.
    // Each tile: one element from A and one from B per thread, so 2 floats = 8 bytes per tile.
    // Total per C element: 2 * (K/TILE) floats = 2K/TILE * 4 bytes.
    // Naive per C element: 2K floats = 2K * 4 bytes.
    // Reduction: TILE-fold.

    double bytes_naive  = 2.0 * K * sizeof(float);                    // per C element
    double bytes_tiled  = 2.0 * (K / TILE_SIZE) * sizeof(float);     // per C element
    double reduction    = bytes_naive / bytes_tiled;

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

    // 清理
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C_naive));
    CUDA_CHECK(cudaFree(d_C_tiled));

    return 0;
}