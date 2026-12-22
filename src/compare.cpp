#include "pcp/compare.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <unordered_map>
#include <vector>

#include "pcp/voxel_key.hpp"

namespace pcp {

CompareResult compare(const FrameOutput& a, const FrameOutput& b, float voxel_size) {
    CompareResult r;
    r.voxels_a = a.voxels.size();
    r.voxels_b = b.voxels.size();
    const float inv = 1.f / voxel_size;

    // Backends return centroids, not voxel keys. When every point of a voxel lies
    // on a voxel face (common in KITTI, whose coordinates are rounded to 1 mm),
    // float rounding can put the centroid just across that face, so a key
    // recomputed from it names the neighboring voxel. So pair voxels by position
    // first, looking in neighboring keys too, and only then by recomputed key.
    constexpr float kPairTol = 1e-4f;  // m; far below the voxel size
    const auto key = [inv](const Point& p) { return voxel_key(p.x, p.y, p.z, inv); };
    const auto dist = [](const Point& p, const Point& q) {
        return std::max({std::fabs(p.x - q.x), std::fabs(p.y - q.y), std::fabs(p.z - q.z)});
    };
    std::unordered_multimap<uint64_t, size_t> index;
    index.reserve(b.voxels.size());
    for (size_t j = 0; j < b.voxels.size(); ++j) index.emplace(key(b.voxels[j]), j);
    std::vector<uint8_t> used(b.voxels.size(), 0);

    const auto pair_up = [&](size_t i, size_t j) {
        const Point& p = a.voxels[i];
        const Point& q = b.voxels[j];
        used[j] = 1;
        r.max_xyz_err = std::max(r.max_xyz_err, dist(p, q));
        r.max_intensity_err = std::max(r.max_intensity_err, std::fabs(p.intensity - q.intensity));
        if (i < a.ground_mask.size() && j < b.ground_mask.size() &&
            a.ground_mask[i] != b.ground_mask[j])
            ++r.ground_mismatches;
    };

    // Pass 1: nearest unused centroid within kPairTol, own or adjacent voxel.
    std::vector<size_t> left;
    for (size_t i = 0; i < a.voxels.size(); ++i) {
        const Point& p = a.voxels[i];
        int64_t x, y, z;
        unpack_key(key(p), x, y, z);
        size_t best = b.voxels.size();
        float best_d = kPairTol;
        for (int64_t dx = -1; dx <= 1; ++dx)
            for (int64_t dy = -1; dy <= 1; ++dy)
                for (int64_t dz = -1; dz <= 1; ++dz) {
                    const auto range = index.equal_range(pack_key(x + dx, y + dy, z + dz));
                    for (auto it = range.first; it != range.second; ++it) {
                        const float d = dist(p, b.voxels[it->second]);
                        if (!used[it->second] && d <= best_d) {
                            best_d = d;
                            best = it->second;
                        }
                    }
                }
        if (best < b.voxels.size()) pair_up(i, best);
        else left.push_back(i);
    }
    // Pass 2: same voxel but a different centroid. Paired so the error is reported.
    for (size_t i : left) {
        const auto range = index.equal_range(key(a.voxels[i]));
        auto it = range.first;
        while (it != range.second && used[it->second]) ++it;
        if (it != range.second) pair_up(i, it->second);
        else ++r.voxel_key_mismatches;
    }
    r.voxel_key_mismatches += size_t(std::count(used.begin(), used.end(), uint8_t(0)));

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
