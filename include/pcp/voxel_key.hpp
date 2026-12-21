#pragma once
#include <cmath>
#include <cstdint>

// Shared between host and device code: works in .cpp and .cu files.
#ifdef __CUDACC__
#define PCP_HD __host__ __device__ __forceinline__
#else
#define PCP_HD inline
#endif

namespace pcp {

// A voxel is identified by its integer index (ix, iy, iz) = floor(p / voxel_size).
// This is the same absolute grid PCL's VoxelGrid uses, so results are comparable.
// Each index is offset by 2^20 and packed into 21 bits of a uint64.
// Sorting by this key orders voxels by x, then y, then z.
constexpr int64_t kKeyOffset = int64_t(1) << 20;
constexpr uint64_t kKeyMask = (uint64_t(1) << 21) - 1;

PCP_HD uint64_t pack_key(int64_t ix, int64_t iy, int64_t iz) {
    return (uint64_t(ix + kKeyOffset) << 42) | (uint64_t(iy + kKeyOffset) << 21) |
           uint64_t(iz + kKeyOffset);
}

PCP_HD uint64_t voxel_key(float x, float y, float z, float inv_voxel) {
    return pack_key(int64_t(floorf(x * inv_voxel)), int64_t(floorf(y * inv_voxel)),
                    int64_t(floorf(z * inv_voxel)));
}

PCP_HD void unpack_key(uint64_t k, int64_t& ix, int64_t& iy, int64_t& iz) {
    ix = int64_t((k >> 42) & kKeyMask) - kKeyOffset;
    iy = int64_t((k >> 21) & kKeyMask) - kKeyOffset;
    iz = int64_t(k & kKeyMask) - kKeyOffset;
}

// Index of a point in a dense 2D grid, or -1 if it falls outside.
PCP_HD int grid_index(float x, float y, float origin_x, float origin_y, float inv_cell,
                      int nx, int ny) {
    int ix = int(floorf((x - origin_x) * inv_cell));
    int iy = int(floorf((y - origin_y) * inv_cell));
    if (ix < 0 || iy < 0 || ix >= nx || iy >= ny) return -1;
    return iy * nx + ix;
}

PCP_HD bool in_roi(float x, float y, float z, float min_x, float max_x, float min_y,
                   float max_y, float min_z, float max_z) {
    return x >= min_x && x < max_x && y >= min_y && y < max_y && z >= min_z && z < max_z;
}

}  // namespace pcp
