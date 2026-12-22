#pragma once
#include <cstddef>
#include <memory>
#include <string>

#include "pcp/types.hpp"

namespace pcp {

// Common interface so the benchmark and checker treat every backend the same.
class Pipeline {
public:
    // Optional: called once per input buffer before timing starts.
    virtual void register_input(const Point*, size_t) {}
    virtual ~Pipeline() = default;
    virtual std::string name() const = 0;
    // Process one frame held in host memory. Fills `out` and, if given, `times`.
    virtual void process(const Point* pts, size_t n, FrameOutput& out,
                         StageTimes* times = nullptr) = 0;
};

// Plain single-threaded C++. The reference for correctness.
std::unique_ptr<Pipeline> make_cpu_pipeline(const Params& p);

// PCL CropBox + VoxelGrid for stages 1-2, then the CPU code for stages 3-4.
// The "how fast is the standard library" baseline. Null if built without PCL.
std::unique_ptr<Pipeline> make_pcl_pipeline(const Params& p);

// CUDA backend. Null if built without CUDA.
std::unique_ptr<Pipeline> make_gpu_pipeline(const Params& p, size_t max_points);

std::unique_ptr<Pipeline> make_pipeline(const std::string& backend, const Params& p,
                                        size_t max_points);

}  // namespace pcp
