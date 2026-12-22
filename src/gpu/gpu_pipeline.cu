// CUDA backend. Stage 1 (crop) is implemented as a worked example of the
// patterns the other stages need: preallocated device buffers, one stream,
// Thrust on that stream, and per-stage timing with CUDA events.
// Stages 2-4 are yours: see the TODO blocks and docs/gpu_stages.md.
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>
#include <thrust/copy.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/reduce.h>
#include <thrust/functional.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/sort.h>
#include <thrust/transform.h>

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
    }

    ~GpuPipeline() override {
        cudaFree(d_in_);
        cudaFree(d_cropped_);
        cudaFree(d_keys_);
        cudaFree(d_reduced_keys_);
        cudaFree(d_reduced_vpoint_);
        cudaFree(d_com_);
        for (auto& e : ev_) cudaEventDestroy(e);
        cudaStreamDestroy(stream_);
    }

    std::string name() const override { return "gpu"; }

    void process(const Point* pts, size_t n, FrameOutput& out, StageTimes* t) override {
        if (n > cap_) throw std::runtime_error("frame larger than max_points");
        auto policy = thrust::cuda::par.on(stream_);

        // ---- H2D ---------------------------------------------------------
        // Note: `pts` is pageable host memory, so this copy is synchronous in
        // practice. Pinned memory (cudaMallocHost) is one of the later
        // optimizations, and it is what makes overlapping frames possible.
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
        // TODO: d_cropped_[0, n_cropped) -> voxel centroids sorted by voxel_key().
        // Output must match cpu::voxel_downsample (same order, same centroids).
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
        // TODO: per-cell min z over the voxels, then the ground mask.

        // ---- Stage 4: occupancy grid --------------------------------------
        CUDA_CHECK(cudaEventRecord(ev_[4], stream_));
        // TODO: count non-ground voxels per cell, threshold to 0/1.

        // ---- D2H ----------------------------------------------------------
        CUDA_CHECK(cudaEventRecord(ev_[5], stream_));
        out.voxels.resize(n_voxels);
        CUDA_CHECK(cudaMemcpyAsync(out.voxels.data(), d_com_ , n_voxels * sizeof(Point), cudaMemcpyDeviceToHost,
                                   stream_));
        // TODO: copy voxels, ground mask and occupancy back into `out`.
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
};

}  // namespace

std::unique_ptr<Pipeline> make_gpu_pipeline(const Params& p, size_t max_points) {
    return std::make_unique<GpuPipeline>(p, max_points);
}

}  // namespace pcp
