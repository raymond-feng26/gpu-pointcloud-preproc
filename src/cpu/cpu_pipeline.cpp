#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <unordered_map>

#include "cpu_stages.hpp"
#include "pcp/pipeline.hpp"
#include "pcp/voxel_key.hpp"

namespace pcp {
namespace cpu {

void crop(const Point* pts, size_t n, const Params& p, std::vector<Point>& out) {
    out.clear();
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const Point& q = pts[i];
        if (in_roi(q.x, q.y, q.z, p.roi_min_x, p.roi_max_x, p.roi_min_y, p.roi_max_y,
                   p.roi_min_z, p.roi_max_z))
            out.push_back(q);
    }
}

void voxel_downsample(const std::vector<Point>& in, const Params& p, std::vector<Point>& out) {
    struct Acc {
        double x = 0, y = 0, z = 0, i = 0;
        uint32_t n = 0;
    };
    const float inv = 1.f / p.voxel_size;
    std::unordered_map<uint64_t, Acc> acc;
    acc.reserve(in.size());
    for (const Point& q : in) {
        Acc& a = acc[voxel_key(q.x, q.y, q.z, inv)];
        a.x += q.x;
        a.y += q.y;
        a.z += q.z;
        a.i += q.intensity;
        a.n += 1;
    }
    std::vector<std::pair<uint64_t, Acc>> items(acc.begin(), acc.end());
    std::sort(items.begin(), items.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    out.resize(items.size());
    for (size_t k = 0; k < items.size(); ++k) {
        const Acc& a = items[k].second;
        out[k] = {float(a.x / a.n), float(a.y / a.n), float(a.z / a.n), float(a.i / a.n)};
    }
}

void remove_ground(const std::vector<Point>& voxels, const Params& p,
                   std::vector<uint8_t>& ground_mask) {
    const GridSpec g = make_grid(p, p.ground_cell_size);
    const float inv = 1.f / g.cell;
    std::vector<float> min_z(size_t(g.nx) * g.ny, std::numeric_limits<float>::infinity());
    std::vector<int> cell(voxels.size());

    // Pass 1: lowest point in every cell.
    for (size_t k = 0; k < voxels.size(); ++k) {
        const Point& q = voxels[k];
        cell[k] = grid_index(q.x, q.y, g.origin_x, g.origin_y, inv, g.nx, g.ny);
        if (cell[k] >= 0) min_z[cell[k]] = std::min(min_z[cell[k]], q.z);
    }
    // Pass 2: label points close to that lowest point, if the cell looks like ground.
    ground_mask.assign(voxels.size(), 0);
    for (size_t k = 0; k < voxels.size(); ++k) {
        if (cell[k] < 0) continue;
        const float mz = min_z[cell[k]];
        ground_mask[k] = (mz < p.max_ground_z && voxels[k].z - mz < p.ground_height_thresh);
    }
}

void occupancy_grid(const std::vector<Point>& voxels, const std::vector<uint8_t>& ground_mask,
                    const Params& p, std::vector<uint8_t>& occ, GridSpec& grid) {
    grid = make_grid(p, p.occ_cell_size);
    const float inv = 1.f / grid.cell;
    std::vector<int> count(size_t(grid.nx) * grid.ny, 0);
    for (size_t k = 0; k < voxels.size(); ++k) {
        if (ground_mask[k]) continue;
        int c = grid_index(voxels[k].x, voxels[k].y, grid.origin_x, grid.origin_y, inv,
                           grid.nx, grid.ny);
        if (c >= 0) ++count[c];
    }
    occ.resize(count.size());
    for (size_t c = 0; c < count.size(); ++c) occ[c] = count[c] >= p.occ_min_points;
}

}  // namespace cpu

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

class CpuPipeline : public Pipeline {
public:
    explicit CpuPipeline(const Params& p) : p_(p) {}
    std::string name() const override { return "cpu"; }

    void process(const Point* pts, size_t n, FrameOutput& out, StageTimes* t) override {
        StageTimes local;
        auto t0 = Clock::now();
        cpu::crop(pts, n, p_, cropped_);
        local.crop = ms_since(t0);

        t0 = Clock::now();
        cpu::voxel_downsample(cropped_, p_, out.voxels);
        local.voxel = ms_since(t0);

        t0 = Clock::now();
        cpu::remove_ground(out.voxels, p_, out.ground_mask);
        local.ground = ms_since(t0);

        t0 = Clock::now();
        cpu::occupancy_grid(out.voxels, out.ground_mask, p_, out.occupancy, out.occ_grid);
        local.occupancy = ms_since(t0);
        if (t) *t = local;
    }

private:
    Params p_;
    std::vector<Point> cropped_;  // reused between frames to avoid reallocating
};

}  // namespace

std::unique_ptr<Pipeline> make_cpu_pipeline(const Params& p) {
    return std::make_unique<CpuPipeline>(p);
}

std::unique_ptr<Pipeline> make_pipeline(const std::string& backend, const Params& p,
                                        size_t max_points) {
    std::unique_ptr<Pipeline> pl;
    if (backend == "cpu") pl = make_cpu_pipeline(p);
    else if (backend == "pcl") pl = make_pcl_pipeline(p);
    else if (backend == "gpu") pl = make_gpu_pipeline(p, max_points);
    else throw std::runtime_error("unknown backend: " + backend + " (cpu | pcl | gpu)");
    if (!pl) throw std::runtime_error("backend '" + backend + "' was not built (see CMake options)");
    return pl;
}

}  // namespace pcp
