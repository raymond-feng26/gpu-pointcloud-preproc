#include "pcp/io.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;

namespace pcp {

GridSpec make_grid(const Params& p, float cell) {
    GridSpec g;
    g.origin_x = p.roi_min_x;
    g.origin_y = p.roi_min_y;
    g.cell = cell;
    g.nx = int(std::ceil((p.roi_max_x - p.roi_min_x) / cell));
    g.ny = int(std::ceil((p.roi_max_y - p.roi_min_y) / cell));
    return g;
}

std::vector<Point> read_kitti_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    const auto bytes = static_cast<size_t>(f.tellg());
    if (bytes % sizeof(Point) != 0)
        throw std::runtime_error(path + ": size is not a multiple of 16 bytes");
    std::vector<Point> pts(bytes / sizeof(Point));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(pts.data()), std::streamsize(bytes));
    return pts;
}

void write_kitti_bin(const std::string& path, const std::vector<Point>& pts) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    f.write(reinterpret_cast<const char*>(pts.data()),
            std::streamsize(pts.size() * sizeof(Point)));
}

std::vector<std::string> list_frames(const std::string& dir) {
    std::vector<std::string> out;
    for (const auto& e : fs::directory_iterator(dir))
        if (e.is_regular_file() && e.path().extension() == ".bin") out.push_back(e.path().string());
    std::sort(out.begin(), out.end());
    if (out.empty()) throw std::runtime_error("no .bin frames in " + dir);
    return out;
}

Params load_params(const std::string& path) {
    Params p;
    std::map<std::string, float*> f = {
        {"roi_min_x", &p.roi_min_x}, {"roi_max_x", &p.roi_max_x},
        {"roi_min_y", &p.roi_min_y}, {"roi_max_y", &p.roi_max_y},
        {"roi_min_z", &p.roi_min_z}, {"roi_max_z", &p.roi_max_z},
        {"voxel_size", &p.voxel_size},
        {"ground_cell_size", &p.ground_cell_size},
        {"ground_height_thresh", &p.ground_height_thresh},
        {"max_ground_z", &p.max_ground_z},
        {"occ_cell_size", &p.occ_cell_size},
    };
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::string line;
    while (std::getline(in, line)) {
        line = line.substr(0, line.find('#'));
        auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string key, val;
        std::istringstream(line.substr(0, eq)) >> key;
        std::istringstream(line.substr(eq + 1)) >> val;
        if (key.empty()) continue;
        if (key == "occ_min_points") p.occ_min_points = std::stoi(val);
        else if (f.count(key)) *f[key] = std::stof(val);
        else throw std::runtime_error("unknown param: " + key);
    }
    return p;
}

}  // namespace pcp
