#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace pcp {

// One LiDAR return. 16 bytes, so a GPU thread can load it as one float4.
// Matches the KITTI velodyne .bin layout: x, y, z, intensity (all float32).
struct alignas(16) Point {
    float x, y, z, intensity;
};
static_assert(sizeof(Point) == 16, "Point must be 16 bytes");

// All tunable parameters of the pipeline. CPU and GPU backends must read the
// same struct so their outputs are directly comparable.
struct Params {
    bool copy_debug = true;
    // Stage 1: region of interest (axis-aligned box, sensor frame, meters)
    float roi_min_x = -40.f, roi_max_x = 40.f;
    float roi_min_y = -20.f, roi_max_y = 20.f;
    float roi_min_z = -2.5f, roi_max_z = 1.0f;

    // Stage 2: voxel downsampling (cubic voxels, centroid per voxel)
    float voxel_size = 0.10f;

    // Stage 3: ground removal on a 2D grid.
    // A point is ground if (z - min_z of its cell) < ground_height_thresh
    // AND that cell's min_z < max_ground_z (rejects cells with no visible ground).
    float ground_cell_size = 0.50f;
    float ground_height_thresh = 0.15f;
    float max_ground_z = -1.4f;  // KITTI LiDAR sits ~1.73 m above the road

    // Stage 4: 2D occupancy grid from non-ground points
    float occ_cell_size = 0.20f;
    int occ_min_points = 2;  // a cell is occupied if it has >= this many obstacle points
};

// Dense 2D grid laid over the ROI's x/y extent.
struct GridSpec {
    float origin_x, origin_y, cell;
    int nx, ny;
};
GridSpec make_grid(const Params& p, float cell);

// Result of one frame. Voxels are sorted by voxel key (see voxel_key.hpp),
// so two correct backends produce the same order.
struct FrameOutput {
    std::vector<Point> voxels;           // downsampled cloud
    std::vector<uint8_t> ground_mask;    // one per voxel: 1 = ground
    std::vector<uint8_t> occupancy;      // ny * nx, row-major (iy * nx + ix)
    GridSpec occ_grid{};
};

// Wall-clock milliseconds per stage for one frame.
struct StageTimes {
    double h2d = 0, crop = 0, voxel = 0, ground = 0, occupancy = 0, d2h = 0;
    double total() const { return h2d + crop + voxel + ground + occupancy + d2h; }
};

}  // namespace pcp
