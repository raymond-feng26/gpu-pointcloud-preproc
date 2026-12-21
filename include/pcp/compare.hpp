#pragma once
#include <string>

#include "pcp/types.hpp"

namespace pcp {

struct CompareResult {
    size_t voxels_a = 0, voxels_b = 0;
    size_t voxel_key_mismatches = 0;  // voxels present in one output but not the other
    float max_xyz_err = 0;            // largest centroid coordinate difference (m)
    float max_intensity_err = 0;
    size_t ground_mismatches = 0;     // over voxels present in both
    size_t occ_mismatches = 0;
    size_t occ_cells = 0;

    // Centroids are float sums on the GPU and double sums on the CPU, so tiny
    // differences are expected. A point sitting exactly on a threshold can then
    // flip its ground label, so a few mismatches out of ~100k are fine.
    bool ok(float xyz_tol = 1e-3f, double label_tol = 1e-3) const;
    std::string summary() const;
};

CompareResult compare(const FrameOutput& a, const FrameOutput& b, float voxel_size);

}  // namespace pcp
