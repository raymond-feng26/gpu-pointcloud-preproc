#pragma once
// Stage implementations shared by the CPU and PCL backends.
#include <vector>

#include "pcp/types.hpp"

namespace pcp::cpu {

void crop(const Point* pts, size_t n, const Params& p, std::vector<Point>& out);

// Centroid (x, y, z, intensity) of every occupied voxel, sorted by voxel key.
void voxel_downsample(const std::vector<Point>& in, const Params& p, std::vector<Point>& out);

void remove_ground(const std::vector<Point>& voxels, const Params& p,
                   std::vector<uint8_t>& ground_mask);

void occupancy_grid(const std::vector<Point>& voxels, const std::vector<uint8_t>& ground_mask,
                    const Params& p, std::vector<uint8_t>& occ, GridSpec& grid);

}  // namespace pcp::cpu
