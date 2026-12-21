#include "pcp/compare.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "pcp/voxel_key.hpp"

namespace pcp {

CompareResult compare(const FrameOutput& a, const FrameOutput& b, float voxel_size) {
    CompareResult r;
    r.voxels_a = a.voxels.size();
    r.voxels_b = b.voxels.size();
    const float inv = 1.f / voxel_size;

    // Both outputs are sorted by voxel key, so walk them like a merge. This
    // still gives a useful report when one side has extra or missing voxels.
    // Keys are recomputed from the centroids: a centroid always lies inside
    // its own voxel, so this recovers the voxel it came from.
    size_t i = 0, j = 0;
    while (i < a.voxels.size() && j < b.voxels.size()) {
        const Point& p = a.voxels[i];
        const Point& q = b.voxels[j];
        const uint64_t ka = voxel_key(p.x, p.y, p.z, inv);
        const uint64_t kb = voxel_key(q.x, q.y, q.z, inv);
        if (ka < kb) { ++r.voxel_key_mismatches; ++i; continue; }
        if (kb < ka) { ++r.voxel_key_mismatches; ++j; continue; }
        r.max_xyz_err = std::max({r.max_xyz_err, std::fabs(p.x - q.x), std::fabs(p.y - q.y),
                                  std::fabs(p.z - q.z)});
        r.max_intensity_err = std::max(r.max_intensity_err, std::fabs(p.intensity - q.intensity));
        if (i < a.ground_mask.size() && j < b.ground_mask.size() &&
            a.ground_mask[i] != b.ground_mask[j])
            ++r.ground_mismatches;
        ++i;
        ++j;
    }
    r.voxel_key_mismatches += (a.voxels.size() - i) + (b.voxels.size() - j);

    r.occ_cells = std::max(a.occupancy.size(), b.occupancy.size());
    if (a.occupancy.size() != b.occupancy.size()) {
        r.occ_mismatches = r.occ_cells;  // grids disagree in shape: count all
    } else {
        for (size_t c = 0; c < a.occupancy.size(); ++c)
            r.occ_mismatches += (a.occupancy[c] != b.occupancy[c]);
    }
    return r;
}

bool CompareResult::ok(float xyz_tol, double label_tol) const {
    const double n = double(std::max<size_t>(1, std::max(voxels_a, voxels_b)));
    const double cells = double(std::max<size_t>(1, occ_cells));
    return voxel_key_mismatches <= label_tol * n && max_xyz_err <= xyz_tol &&
           ground_mismatches <= label_tol * n && occ_mismatches <= label_tol * cells;
}

std::string CompareResult::summary() const {
    char buf[320];
    std::snprintf(buf, sizeof buf,
                  "voxels %zu vs %zu, key mismatches %zu, max xyz err %.2e m, "
                  "max intensity err %.2e, ground mismatches %zu, occupancy mismatches %zu/%zu",
                  voxels_a, voxels_b, voxel_key_mismatches, max_xyz_err, max_intensity_err,
                  ground_mismatches, occ_mismatches, occ_cells);
    return buf;
}

}  // namespace pcp
