#include "compaction.cuh"
#include <cstdio>
#include <cmath>

__global__ void generateMaskKernel(const Point3D* __restrict__ points, int* __restrict__ mask, int n, SpatialPredicate pred)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;

    Point3D p = points[i];
    int valid = 1;

    if (p.z < pred.min_z || p.z > pred.max_z) 
        valid = 0;

    if (valid && pred.max_range > 0.0f) 
    {
        float r2 = p.x * p.x + p.y * p.y + p.z * p.z;
        if (r2 > pred.max_range * pred.max_range) 
            valid = 0;
    }

    if (valid && pred.fov_half_deg > 0.0f) 
    {
        float angle = fabsf(atan2f(p.y, p.x));
        float limit = pred.fov_half_deg * (3.14159265358979f / 180.0f);
        if (angle > limit) 
            valid = 0;
    }

    mask[i] = valid;
}

__global__ void scanBlocksKernel(const int* __restrict__ g_in, int* __restrict__ g_out, int* __restrict__ block_sums, int n)
{
    __shared__ int s[SHARED_MEM_INTS];

    int tid = threadIdx.x;
    int base = blockIdx.x * ELEMENTS_PER_BLOCK;

    int ai = tid;
    int bi = tid + BLOCK_SIZE;
    int ai_pad = ai + CONFLICT_FREE_OFFSET(ai);
    int bi_pad = bi + CONFLICT_FREE_OFFSET(bi);

    s[ai_pad] = (base + ai < n) ? g_in[base + ai] : 0;
    s[bi_pad] = (base + bi < n) ? g_in[base + bi] : 0;

    int offset = 1;
    for (int d = BLOCK_SIZE; d > 0; d >>= 1) 
    {
        __syncthreads();
        if (tid < d) 
        {
            int left = offset * (2 * tid + 1) - 1;
            int right = offset * (2 * tid + 2) - 1;
            s[right + CONFLICT_FREE_OFFSET(right)] += s[left  + CONFLICT_FREE_OFFSET(left)];
        }
        offset <<= 1;
    }

    __syncthreads();
    if (tid == 0) 
    {
        int root = ELEMENTS_PER_BLOCK - 1;
        int root_pad = root + CONFLICT_FREE_OFFSET(root);
        if (block_sums) 
            block_sums[blockIdx.x] = s[root_pad];
        s[root_pad] = 0;
    }

    for (int d = 1; d <= BLOCK_SIZE; d <<= 1) 
    {
        offset >>= 1;
        __syncthreads();
        if (tid < d) 
        {
            int left = offset * (2 * tid + 1) - 1;
            int right = offset * (2 * tid + 2) - 1;
            int lp = left + CONFLICT_FREE_OFFSET(left);
            int rp = right + CONFLICT_FREE_OFFSET(right);
            int tmp = s[lp];
            s[lp] = s[rp];
            s[rp] += tmp;
        }
    }

    __syncthreads();

    if (base + ai < n) 
        g_out[base + ai] = s[ai_pad];
    if (base + bi < n) 
        g_out[base + bi] = s[bi_pad];
}

__global__ void addBlockSumsKernel(int* __restrict__ data, const int* __restrict__ block_sums, int n)
{
    int i = blockIdx.x * ELEMENTS_PER_BLOCK + threadIdx.x;
    int add = block_sums[blockIdx.x];

    if (i < n)
        data[i] += add;
    if (i + BLOCK_SIZE < n) 
        data[i + BLOCK_SIZE] += add;
}

__global__ void scatterKernel(const Point3D* __restrict__ input, const int* __restrict__ mask, const int* __restrict__ prefix, Point3D* __restrict__ output, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) 
        return;
    if (mask[i]) 
        output[prefix[i]] = input[i];
}

void deviceExclusiveScan(int* d_data, int n)
{
    int numBlocks = (n + ELEMENTS_PER_BLOCK - 1) / ELEMENTS_PER_BLOCK;

    if (numBlocks == 1) 
    {
        scanBlocksKernel<<<1, BLOCK_SIZE>>>(d_data, d_data, nullptr, n);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    int *d_out, *d_block_sums;
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_block_sums, numBlocks * sizeof(int)));

    scanBlocksKernel<<<numBlocks, BLOCK_SIZE>>>(d_data, d_out, d_block_sums, n);
    CUDA_CHECK(cudaGetLastError());

    deviceExclusiveScan(d_block_sums, numBlocks);

    addBlockSumsKernel<<<numBlocks, BLOCK_SIZE>>>(d_out, d_block_sums, n);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(d_data, d_out, n * sizeof(int), cudaMemcpyDeviceToDevice));

    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_block_sums));
}

void parallelStreamCompaction(const Point3D* d_points, int n, SpatialPredicate pred, Point3D* d_output, int* h_output_count)
{
    int *d_mask, *d_prefix;
    CUDA_CHECK(cudaMalloc(&d_mask,   n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_prefix, n * sizeof(int)));

    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    generateMaskKernel<<<blocks, threads>>>(d_points, d_mask, n, pred);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(d_prefix, d_mask, n * sizeof(int), cudaMemcpyDeviceToDevice));
    deviceExclusiveScan(d_prefix, n);

    int last_prefix, last_mask;
    CUDA_CHECK(cudaMemcpy(&last_prefix, d_prefix + n - 1, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&last_mask, d_mask + n - 1, sizeof(int), cudaMemcpyDeviceToHost));
    *h_output_count = last_prefix + last_mask;

    scatterKernel<<<blocks, threads>>>(d_points, d_mask, d_prefix, d_output, n);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaFree(d_mask));
    CUDA_CHECK(cudaFree(d_prefix));
}

static bool cpuPredicate(const Point3D& p, const SpatialPredicate& pred)
{
    if (p.z < pred.min_z || p.z > pred.max_z) 
        return false;
    if (pred.max_range > 0.0f) 
    {
        float r2 = p.x*p.x + p.y*p.y + p.z*p.z;
        if (r2 > pred.max_range * pred.max_range) return false;
    }
    if (pred.fov_half_deg > 0.0f) 
    {
        float angle = fabsf(atan2f(p.y, p.x));
        float limit = pred.fov_half_deg * (3.14159265358979f / 180.0f);
        if (angle > limit) 
            return false;
    }
    return true;
}

int cpuReferenceCompaction(const Point3D* points, int n, SpatialPredicate pred, Point3D* output)
{
    int count = 0;
    for (int i = 0; i < n; ++i)
        if (cpuPredicate(points[i], pred))
            output[count++] = points[i];
    return count;
}