// CUDA backend. Stage 1 (crop) is implemented as a worked example of the
// patterns the other stages need: preallocated device buffers, one stream,
// Thrust on that stream, and per-stage timing with CUDA events.
// Stages 2-4 are yours: see the TODO blocks and docs/gpu_stages.md.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <new>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>
#include <cuda/std/limits>
#include <thrust/copy.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/reduce.h>
#include <thrust/functional.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <cuda/atomic>
#include <thrust/fill.h>
#include <limits>

#include "pcp/pipeline.hpp"
#include "pcp/types.hpp"
#include "pcp/voxel_key.hpp"

#define CUDA_CHECK(call)                                                              \
    do {                                                                              \
        cudaError_t err_ = (call);                                                    \
        if (err_ != cudaSuccess)                                                      \
            throw std::runtime_error(std::string(#call) + ": " + cudaGetErrorString(err_)); \
    } while (0)

namespace pcp {
namespace {

struct InRoi {
    Params p;
    __host__ __device__ bool operator()(const Point& q) const {
        return in_roi(q.x, q.y, q.z, p.roi_min_x, p.roi_max_x, p.roi_min_y, p.roi_max_y,
                      p.roi_min_z, p.roi_max_z);
    }
};

struct reduced_voxel_point {
        float x, y, z, intensity;
        int point_cnt;
    };

struct Key_Calc {
    float inv_voxel;
    __host__ __device__ uint64_t operator()(const Point& q) const {
        return voxel_key(q.x, q.y, q.z, inv_voxel);
    }
};

struct Point_To_Reduced_Point{
    __host__ __device__ reduced_voxel_point operator()(const Point& p) const {
        return reduced_voxel_point{p.x,p.y,p.z,p.intensity,1};
    }
};

struct Point_Reduce{
    __host__ __device__ reduced_voxel_point operator()(const reduced_voxel_point& p, const reduced_voxel_point& q) const{
        return reduced_voxel_point{p.x+q.x,p.y+q.y,p.z+q.z,p.intensity+q.intensity,p.point_cnt+q.point_cnt};
    }
};

struct COM{
    __host__ __device__ Point operator()(const reduced_voxel_point& p) const{
        return Point{p.x/p.point_cnt, p.y/p.point_cnt, p.z/p.point_cnt, p.intensity/p.point_cnt};
    }
};

struct Cell_Calc{
    GridSpec g;
    __host__ __device__ int operator()(const Point& p) const{
        return grid_index(p.x, p.y, g.origin_x, g.origin_y, 1.f/g.cell, g.nx, g.ny);
    }
};

__global__ void cell_min_z_kernel(const Point* voxels, const int* cell_idx,
                                  float* cell_min_z, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  
    if (i >= n) return;                           
    if (cell_idx[i] == -1) return;
    cuda::atomic_ref<float, cuda::thread_scope_device> ref(cell_min_z[cell_idx[i]]);
    ref.fetch_min(voxels[i].z, cuda::memory_order_relaxed);
}

__global__ void ground_mask_kernel(const Point* voxels, const int* cell_idx,
                                   const float* cell_min_z, uint8_t* mask, int n,
                                   float max_ground_z, float height_thresh) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; 
    if (i >= n) return; 
    if(cell_idx[i] == -1){
        mask[i]=0;
        return;
    }
    if(((voxels[i].z-cell_min_z[cell_idx[i]])< height_thresh) && (cell_min_z[cell_idx[i]] < max_ground_z)){
        mask[i]=1;
    }
    else{
        mask[i]=0;
    }
}

__global__ void occ_count_kernel(const Point* voxels, const uint8_t* mask,
                                 int* count, int n, GridSpec g) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  
    if (i >= n) return;                              
    int idx=Cell_Calc{g}(voxels[i]);
    if(idx==-1) return;
    if(mask[i] == 1) return;
    cuda::atomic_ref<int, cuda::thread_scope_device> ref(count[idx]);
    ref.fetch_add(1, cuda::memory_order_relaxed);
}

__global__ void occ_threshold_kernel(const int* count, uint8_t* occ,
                                     int n_cells, int min_points) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; 
    if (i >= n_cells) return;  
    if(count[i]>=min_points){
        occ[i]=1;
    }
    else{
        occ[i]=0;
    }
}

struct FrameArena {
    using value_type = char;   
    char* base = nullptr;     
    size_t size = 0;           
    size_t used = 0;          

    char* allocate(std::ptrdiff_t n) {
        size_t alignment=256;
        size_t aligned = (used + alignment - 1) & ~(alignment - 1);
        if(n<0 || aligned > size || static_cast<size_t>(n) > (size-aligned)){
            throw std::bad_alloc();
        }
        char* ptr= base+aligned;
        used= aligned+n;
        return ptr;
    }
    void deallocate(char*, size_t) {}   
};

class GpuPipeline : public Pipeline {
public:
    GpuPipeline(const Params& p, size_t max_points) : p_(p), cap_(max_points) {
        CUDA_CHECK(cudaStreamCreate(&stream_));
        for (auto& e : ev_) CUDA_CHECK(cudaEventCreate(&e));
        // Allocate everything once. cudaMalloc inside process() would dominate
        // the per-frame time and hide what the kernels actually cost.
        CUDA_CHECK(cudaMalloc(&d_in_, cap_ * sizeof(Point)));
        CUDA_CHECK(cudaMalloc(&d_cropped_, cap_ * sizeof(Point)));
        // TODO(stage 2+): allocate the buffers your stages need here, e.g.
        //   uint64_t* d_keys_;  Point* d_voxels_;  float* d_cell_min_z_; ...
        // and free them in the destructor.
        CUDA_CHECK(cudaMalloc(&d_keys_ , cap_ * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_reduced_keys_ , cap_ * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_reduced_vpoint_ , cap_ * sizeof(reduced_voxel_point)));
        CUDA_CHECK(cudaMalloc(&d_com_, cap_ * sizeof(Point)));
        CUDA_CHECK(cudaMalloc(&d_cell_idx_, cap_ * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_cell_min_z_, make_grid(p_, p_.ground_cell_size).nx * make_grid(p_, p_.ground_cell_size).ny * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ground_mask_, cap_* sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_occ_, make_grid(p_, p_.occ_cell_size).nx * make_grid(p_, p_.occ_cell_size).ny * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_occ_count_, make_grid(p_, p_.occ_cell_size).nx * make_grid(p_, p_.occ_cell_size).ny * sizeof(int)));
        arena_.size = cap_ * 64;
        CUDA_CHECK(cudaMalloc(&arena_.base, arena_.size));
    }   

    ~GpuPipeline() override {
        cudaFree(d_in_);
        cudaFree(d_cropped_);
        cudaFree(d_keys_);
        cudaFree(d_reduced_keys_);
        cudaFree(d_reduced_vpoint_);
        cudaFree(d_com_);
        cudaFree(d_cell_idx_);
        cudaFree(d_cell_min_z_);
        cudaFree(d_ground_mask_);
        cudaFree(d_occ_);
        cudaFree(d_occ_count_);
        cudaFree(arena_.base);
        for (auto& e : ev_) cudaEventDestroy(e);
        cudaStreamDestroy(stream_);
        for (auto& p : registered_) cudaHostUnregister(const_cast<Point*>(p));
    }

    std::string name() const override { return "gpu"; }

    void register_input(const Point* pts, size_t n) override {
        CUDA_CHECK(cudaHostRegister(const_cast<Point*>(pts),n* sizeof(Point), cudaHostRegisterDefault));
        registered_.push_back(const_cast<Point*>(pts));
    }

    void process(const Point* pts, size_t n, FrameOutput& out, StageTimes* t) override {
        if (n > cap_) throw std::runtime_error("frame larger than max_points");
        arena_.used = 0;
        auto policy = thrust::cuda::par(arena_).on(stream_);

        // ---- H2D ---------------------------------------------------------
        CUDA_CHECK(cudaEventRecord(ev_[0], stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_in_, pts, n * sizeof(Point), cudaMemcpyHostToDevice,
                                   stream_));

        // ---- Stage 1: crop (stream compaction) ----------------------------
        CUDA_CHECK(cudaEventRecord(ev_[1], stream_));
        auto in_begin = thrust::device_pointer_cast(d_in_);
        auto out_begin = thrust::device_pointer_cast(d_cropped_);
        auto out_end = thrust::copy_if(policy, in_begin, in_begin + n, out_begin, InRoi{p_});
        const size_t n_cropped = size_t(out_end - out_begin);

        // ---- Stage 2: voxel downsample ------------------------------------
        CUDA_CHECK(cudaEventRecord(ev_[2], stream_));
        
        auto keys_begin = thrust::device_pointer_cast(d_keys_);
        thrust::transform(
            policy,
            out_begin, out_begin + n_cropped,
            keys_begin,
            Key_Calc{1.f/p_.voxel_size}
        );
        
        thrust::sort_by_key(policy, keys_begin, keys_begin+ n_cropped, out_begin);
        auto acc_begin = thrust::make_transform_iterator(out_begin, Point_To_Reduced_Point{});
        auto rkeys_begin = thrust::device_pointer_cast(d_reduced_keys_);
        auto ends = thrust::reduce_by_key(
            policy,
            keys_begin,keys_begin+n_cropped,
            acc_begin,
            rkeys_begin,
            thrust::device_pointer_cast(d_reduced_vpoint_),
            thrust::equal_to<uint64_t>(),
            Point_Reduce{}
        );
        size_t n_voxels = size_t(ends.first-rkeys_begin);

        thrust::transform(
            policy,
            thrust::device_pointer_cast(d_reduced_vpoint_), thrust::device_pointer_cast(d_reduced_vpoint_)+n_voxels,
            thrust::device_pointer_cast(d_com_),
            COM{}
        );

        // ---- Stage 3: ground removal --------------------------------------
        CUDA_CHECK(cudaEventRecord(ev_[3], stream_));
        GridSpec g = make_grid(p_, p_.ground_cell_size);

        thrust::transform(
            policy,
            thrust::device_pointer_cast(d_com_), thrust::device_pointer_cast(d_com_) + n_voxels,
            thrust::device_pointer_cast(d_cell_idx_),
            Cell_Calc{g}
        );

        thrust::fill(policy,thrust::device_pointer_cast(d_cell_min_z_),thrust::device_pointer_cast(d_cell_min_z_)+g.nx*g.ny, std::numeric_limits<float>::infinity());
        const int bs = 256; 
        cell_min_z_kernel<<<(n_voxels + bs - 1) / bs, bs, 0, stream_>>>(
            d_com_, d_cell_idx_, d_cell_min_z_, int(n_voxels));
        

        ground_mask_kernel<<<(n_voxels + bs - 1) / bs, bs, 0, stream_>>>(
            d_com_, d_cell_idx_, d_cell_min_z_,d_ground_mask_ , int(n_voxels), p_.max_ground_z, p_.ground_height_thresh);
        // ---- Stage 4: occupancy grid --------------------------------------
        CUDA_CHECK(cudaEventRecord(ev_[4], stream_));
        GridSpec og = make_grid(p_, p_.occ_cell_size);
        CUDA_CHECK(cudaMemsetAsync(d_occ_count_, 0, og.nx*og.ny * sizeof(int), stream_));
        occ_count_kernel<<<(n_voxels + bs - 1) / bs, bs, 0, stream_>>>(
            d_com_, d_ground_mask_, d_occ_count_, int(n_voxels), og);
        occ_threshold_kernel<<<(og.nx*og.ny + bs - 1) / bs, bs, 0, stream_>>>(
            d_occ_count_, d_occ_, og.nx*og.ny, p_.occ_min_points);

        // ---- D2H ----------------------------------------------------------
        CUDA_CHECK(cudaEventRecord(ev_[5], stream_));
        
        out.occupancy.resize(og.nx*og.ny);
        out.occ_grid = og;
        if (p_.copy_debug){
            out.voxels.resize(n_voxels);
            out.ground_mask.resize(n_voxels);
            CUDA_CHECK(cudaMemcpyAsync(out.ground_mask.data(), d_ground_mask_ , n_voxels * sizeof(uint8_t), cudaMemcpyDeviceToHost,
                                    stream_));
            CUDA_CHECK(cudaMemcpyAsync(out.voxels.data(), d_com_ , n_voxels * sizeof(Point), cudaMemcpyDeviceToHost,
                                    stream_));
        }
        
        CUDA_CHECK(cudaMemcpyAsync(out.occupancy.data(), d_occ_ , og.nx*og.ny * sizeof(uint8_t), cudaMemcpyDeviceToHost,
                                   stream_));

        // (The voxels and mask are copied back only so check_backends can
        // verify them. On a robot you would copy just the occupancy grid.)
        CUDA_CHECK(cudaEventRecord(ev_[6], stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));

        if (t) {
            float ms[6];
            for (int i = 0; i < 6; ++i)
                CUDA_CHECK(cudaEventElapsedTime(&ms[i], ev_[i], ev_[i + 1]));
            t->h2d = ms[0];
            t->crop = ms[1];
            t->voxel = ms[2];
            t->ground = ms[3];
            t->occupancy = ms[4];
            t->d2h = ms[5];
        }
    }

    

private:
    Params p_;
    size_t cap_;
    cudaStream_t stream_{};
    cudaEvent_t ev_[7]{};
    Point* d_in_ = nullptr;
    Point* d_cropped_ = nullptr;
    uint64_t* d_keys_ = nullptr;
    uint64_t* d_reduced_keys_ = nullptr;
    reduced_voxel_point* d_reduced_vpoint_ = nullptr;
    Point* d_com_ = nullptr;
    int* d_cell_idx_ = nullptr;
    float* d_cell_min_z_ = nullptr;
    uint8_t* d_ground_mask_ = nullptr;
    int* d_occ_count_ = nullptr;
    uint8_t* d_occ_ = nullptr;
    std::vector<Point*> registered_;
    FrameArena arena_; 
};

}  // namespace

std::unique_ptr<Pipeline> make_gpu_pipeline(const Params& p, size_t max_points) {
    return std::make_unique<GpuPipeline>(p, max_points);
}

}  // namespace pcp
