#include "compaction.cuh"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cassert>
#include <ctime>
#include <algorithm>

static unsigned int lcg_state = 1234567891u;
static inline float lcg_float()
{
    lcg_state = lcg_state * 1664525u + 1013904223u;
    return (float)(lcg_state >> 8) / (float)(1u << 24);
}
static inline float lcg_range(float lo, float hi)
{
    return lo + lcg_float() * (hi - lo);
}

struct GpuTimer 
{
    cudaEvent_t start, stop;
    GpuTimer()
    {
        cudaEventCreate(&start); 
        cudaEventCreate(&stop); 
    }

    ~GpuTimer() 
    { 
        cudaEventDestroy(start); 
        cudaEventDestroy(stop); 
    }

    void begin() 
    { 
        cudaEventRecord(start); 
    }

    float end()
    {
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms = 0;
        cudaEventElapsedTime(&ms, start, stop);
        return ms;
    }
};

static void generatePointCloud(Point3D* h_points, int n, float invalid_fraction)
{
    lcg_state = 987654321u;
    for (int i = 0; i < n; ++i) 
    {
        bool make_invalid = (lcg_float() < invalid_fraction);
        if (make_invalid) 
        {
            int mode = (int)(lcg_float() * 3.0f) % 3;
            
            if (mode == 0) 
            {
                h_points[i].x = lcg_range(-50.0f, 50.0f);
                h_points[i].y = lcg_range(-50.0f, 50.0f);
                h_points[i].z = lcg_range(-0.5f, 0.39f);
            } 
            
            else if (mode == 1) 
            {
                float r = lcg_range(61.0f, 120.0f);
                float theta = lcg_range(0.0f, 6.28318f);
                h_points[i].x = r * cosf(theta);
                h_points[i].y = r * sinf(theta);
                h_points[i].z = lcg_range(0.5f, 5.0f);
            } 
            
            else 
            {
                h_points[i].x = lcg_range(-5.0f, 5.0f);
                h_points[i].y = lcg_range(20.0f, 60.0f);
                h_points[i].z = lcg_range(0.5f, 5.0f);
            }

        } 
        
        else 
        {
            h_points[i].x = lcg_range(-20.0f, 20.0f);
            h_points[i].y = lcg_range(-20.0f, 20.0f);
            h_points[i].z = lcg_range(0.5f,    5.0f);
        }
    }
}

static bool verifyOutputs(const Point3D* gpu_out, const Point3D* cpu_out, int count, float tol = 1e-6f)
{
    for (int i = 0; i < count; ++i) 
    {
        if (fabsf(gpu_out[i].x - cpu_out[i].x) > tol || fabsf(gpu_out[i].y - cpu_out[i].y) > tol || fabsf(gpu_out[i].z - cpu_out[i].z) > tol)
        {
            fprintf(stderr, "  MISMATCH at index %d: GPU (%.6f %.6f %.6f) vs CPU (%.6f %.6f %.6f)\n", i, gpu_out[i].x, gpu_out[i].y, gpu_out[i].z, cpu_out[i].x, cpu_out[i].y, cpu_out[i].z);
            return false;
        }
    }
    return true;
}

__global__ void fakeDensityKernel(const Point3D* __restrict__ pts, int* __restrict__ out, int n, float eps)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) 
        return;
    int count = 0;
    float eps2 = eps * eps;
    for (int j = 0; j < n; j += 128) 
    {
        float dx = pts[i].x - pts[j].x;
        float dy = pts[i].y - pts[j].y;
        float dz = pts[i].z - pts[j].z;
        if (dx*dx + dy*dy + dz*dz < eps2) 
            ++count;
    }
    out[i] = count;
}

static float timeDownstreamKernel(const Point3D* d_pts, int n, float eps, int reps = 3)
{
    int* d_dummy;
    CUDA_CHECK(cudaMalloc(&d_dummy, n * sizeof(int)));
    int threads = 256;
    int blocks  = (n + threads - 1) / threads;
    GpuTimer t;
    fakeDensityKernel<<<blocks, threads>>>(d_pts, d_dummy, n, eps);
    cudaDeviceSynchronize();

    t.begin();
    for (int r = 0; r < reps; ++r)
        fakeDensityKernel<<<blocks, threads>>>(d_pts, d_dummy, n, eps);
    float ms = t.end() / reps;

    CUDA_CHECK(cudaFree(d_dummy));
    return ms;
}

static void testCorrectness()
{
    printf("  TEST 1 – CORRECTNESS\n");

    const int N = 1 << 20;
    const float INVALID_FRAC = 0.65f;

    Point3D* h_pts = new Point3D[N];
    generatePointCloud(h_pts, N, INVALID_FRAC);

    struct 
    { 
        const char* name; 
        SpatialPredicate p; 
    } cases[] = {
        { "Ground-plane cull",
          { 0.4f, 50.0f,  0.0f,  0.0f } },
        { "Range gate (60 m)",
          {-1.0f, 50.0f, 60.0f,  0.0f } },
        { "FOV gate (120°)",
          {-1.0f, 50.0f,  0.0f, 60.0f } },
        { "Combined",
          { 0.4f, 50.0f, 60.0f, 60.0f } },
    };

    Point3D *d_pts, *d_out;
    CUDA_CHECK(cudaMalloc(&d_pts, N * sizeof(Point3D)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(Point3D)));
    CUDA_CHECK(cudaMemcpy(d_pts, h_pts, N * sizeof(Point3D), cudaMemcpyHostToDevice));

    Point3D* h_gpu_out = new Point3D[N];
    Point3D* h_cpu_out = new Point3D[N];

    bool all_pass = true;
    for (auto& c : cases) 
    {
        int gpu_count = 0;
        parallelStreamCompaction(d_pts, N, c.p, d_out, &gpu_count);
        CUDA_CHECK(cudaMemcpy(h_gpu_out, d_out, gpu_count * sizeof(Point3D), cudaMemcpyDeviceToHost));

        int cpu_count = cpuReferenceCompaction(h_pts, N, c.p, h_cpu_out);
        bool pass = (gpu_count == cpu_count) && verifyOutputs(h_gpu_out, h_cpu_out, gpu_count);
        all_pass &= pass;
        printf("  %-28s  valid=%7d  %s\n", c.name, gpu_count, pass ? "PASS" : "FAIL");
    }
    printf("  Overall: %s\n\n", all_pass ? "ALL PASS" : "FAILURES DETECTED");

    CUDA_CHECK(cudaFree(d_pts));
    CUDA_CHECK(cudaFree(d_out));
    delete[] h_pts;
    delete[] h_gpu_out;
    delete[] h_cpu_out;
}

static void testSparsitySweep()
{
    printf("  TEST 2 – SPARSITY SWEEP  (N = 2^20)\n");
    printf("  %-10s  %-12s  %-18s  %-18s  %-12s\n", "Invalid%", "Valid pts", "Compact (ms)", "Downstream (ms)", "Net gain");

    const int N = 1 << 20;
    SpatialPredicate pred{ 0.4f, 50.0f, 60.0f, 60.0f };

    Point3D *h_pts = new Point3D[N];
    Point3D *d_pts = nullptr, *d_compact = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pts,     N * sizeof(Point3D)));
    CUDA_CHECK(cudaMalloc(&d_compact, N * sizeof(Point3D)));

    int* d_dummy;
    CUDA_CHECK(cudaMalloc(&d_dummy, N * sizeof(int)));

    GpuTimer timer;

    float sparsities[] = { 0.1f, 0.3f, 0.5f, 0.7f, 0.9f };
    for (float sp : sparsities) 
    {
        generatePointCloud(h_pts, N, sp);
        CUDA_CHECK(cudaMemcpy(d_pts, h_pts, N * sizeof(Point3D), cudaMemcpyHostToDevice));

        int dummy_count = 0;
        parallelStreamCompaction(d_pts, N, pred, d_compact, &dummy_count);
        cudaDeviceSynchronize();

        const int reps = 5;
        timer.begin();
        for (int r = 0; r < reps; ++r) 
        {
            int cnt;
            parallelStreamCompaction(d_pts, N, pred, d_compact, &cnt);
        }

        float compact_ms = timer.end() / reps;

        int valid_count = 0;
        parallelStreamCompaction(d_pts, N, pred, d_compact, &valid_count);
        cudaDeviceSynchronize();

        float ds_uncompact = timeDownstreamKernel(d_pts, N, 2.0f);
        float ds_compact   = timeDownstreamKernel(d_compact, valid_count, 2.0f);

        float savings = ds_uncompact - ds_compact;
        float net = savings - compact_ms;

        printf("  %-10.0f  %-12d  %-18.3f  %-18.3f  %+.3f ms\n", sp * 100.0f, valid_count, compact_ms, ds_compact, net);
    }
    printf("\n");

    CUDA_CHECK(cudaFree(d_pts));
    CUDA_CHECK(cudaFree(d_compact));
    CUDA_CHECK(cudaFree(d_dummy));
    delete[] h_pts;
}

static void testScaleSweep()
{
    printf("  TEST 3 – SCALE SWEEP  (invalid fraction = 70%%)\n");
    printf("  %-10s  %-12s  %-15s  %-15s\n", "N (pts)", "Valid pts", "Compact (ms)", "GB/s effective");

    SpatialPredicate pred{ 0.4f, 50.0f, 60.0f, 0.0f };
    const float INVALID_FRAC = 0.70f;

    for (int log2n = 16; log2n <= 24; ++log2n) 
    {
        int N = 1 << log2n;

        Point3D *h_pts = new Point3D[N];
        generatePointCloud(h_pts, N, INVALID_FRAC);

        Point3D *d_pts, *d_out;
        CUDA_CHECK(cudaMalloc(&d_pts, N * sizeof(Point3D)));
        CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(Point3D)));
        CUDA_CHECK(cudaMemcpy(d_pts, h_pts, N * sizeof(Point3D), cudaMemcpyHostToDevice));

        int cnt;
        parallelStreamCompaction(d_pts, N, pred, d_out, &cnt);
        cudaDeviceSynchronize();

        const int reps = 5;
        GpuTimer timer;
        timer.begin();
        for (int r = 0; r < reps; ++r)
            parallelStreamCompaction(d_pts, N, pred, d_out, &cnt);
        float ms = timer.end() / reps;

        double bytes = (double)(N + cnt) * sizeof(Point3D);
        double gb_s = (bytes / 1e9) / (ms / 1e3);

        printf("  2^%-7d  %-12d  %-15.3f  %.2f\n", log2n, cnt, ms, gb_s);

        CUDA_CHECK(cudaFree(d_pts));
        CUDA_CHECK(cudaFree(d_out));
        delete[] h_pts;
    }
    printf("\n");
}

int main(int argc, char* argv[])
{
    testCorrectness();
    testSparsitySweep();
    testScaleSweep();
    return 0;
}
