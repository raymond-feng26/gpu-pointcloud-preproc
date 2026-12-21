#pragma once
#include <string>
#include <vector>

#include "pcp/types.hpp"

namespace pcp {

// KITTI velodyne .bin: a flat array of float32 (x, y, z, intensity).
std::vector<Point> read_kitti_bin(const std::string& path);
void write_kitti_bin(const std::string& path, const std::vector<Point>& pts);

// All *.bin files in a directory, sorted by name. Throws if none are found.
std::vector<std::string> list_frames(const std::string& dir);

// Parse "key = value" lines into Params. Unknown keys throw, so typos are caught.
Params load_params(const std::string& path);

}  // namespace pcp
