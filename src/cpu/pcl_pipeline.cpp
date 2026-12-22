// Baseline built on PCL's CropBox and VoxelGrid, the filters most ROS
// perception code uses. Stages 3-4 reuse the plain CPU code (PCL has no
// direct equivalent of this grid-based ground filter).
#include <algorithm>
#include <chrono>
#include <cmath>

#include <pcl/filters/crop_box.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include "cpu_stages.hpp"
#include "pcp/pipeline.hpp"
#include "pcp/voxel_key.hpp"

namespace pcp {
namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

class PclPipeline : public Pipeline {
public:
    explicit PclPipeline(const Params& p)
        : p_(p), in_(new pcl::PointCloud<pcl::PointXYZI>),
          cropped_(new pcl::PointCloud<pcl::PointXYZI>) {
        crop_.setMin(Eigen::Vector4f(p.roi_min_x, p.roi_min_y, p.roi_min_z, 1.f));
        // CropBox keeps points that lie exactly on the max faces, in_roi() drops
        // them. Step the max down by one float so both use the same half-open box.
        const auto below = [](float v) { return std::nextafter(v, -INFINITY); };
        crop_.setMax(Eigen::Vector4f(below(p.roi_max_x), below(p.roi_max_y),
                                     below(p.roi_max_z), 1.f));
        voxel_.setLeafSize(p.voxel_size, p.voxel_size, p.voxel_size);
    }
    std::string name() const override { return "pcl"; }

    void process(const Point* pts, size_t n, FrameOutput& out, StageTimes* t) override {
        StageTimes local;

        // Converting to pcl::PointXYZI (32 bytes per point) is a real cost for
        // PCL users, so it is reported in the h2d slot ("input conversion").
        auto t0 = Clock::now();
        in_->resize(n);
        for (size_t i = 0; i < n; ++i) {
            auto& q = (*in_)[i];
            q.x = pts[i].x;
            q.y = pts[i].y;
            q.z = pts[i].z;
            q.intensity = pts[i].intensity;
        }
        local.h2d = ms_since(t0);

        t0 = Clock::now();
        crop_.setInputCloud(in_);
        crop_.filter(*cropped_);
        local.crop = ms_since(t0);

        t0 = Clock::now();
        voxel_.setInputCloud(cropped_);
        voxel_.filter(voxels_);
        local.voxel = ms_since(t0);

        // Not timed: put PCL's output in our voxel-key order so it can be
        // compared point by point with the other backends.
        const float inv = 1.f / p_.voxel_size;
        out.voxels.resize(voxels_.size());
        for (size_t i = 0; i < voxels_.size(); ++i) {
            const auto& q = voxels_[i];
            out.voxels[i] = {q.x, q.y, q.z, q.intensity};
        }
        std::sort(out.voxels.begin(), out.voxels.end(), [inv](const Point& a, const Point& b) {
            return voxel_key(a.x, a.y, a.z, inv) < voxel_key(b.x, b.y, b.z, inv);
        });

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
    pcl::PointCloud<pcl::PointXYZI>::Ptr in_, cropped_;
    pcl::PointCloud<pcl::PointXYZI> voxels_;
    pcl::CropBox<pcl::PointXYZI> crop_;
    pcl::VoxelGrid<pcl::PointXYZI> voxel_;
};

}  // namespace

std::unique_ptr<Pipeline> make_pcl_pipeline(const Params& p) {
    return std::make_unique<PclPipeline>(p);
}

}  // namespace pcp
