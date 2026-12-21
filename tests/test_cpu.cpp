// Unit tests for the CPU reference. If these pass, the CPU backend is a
// trustworthy reference for checking the GPU one.
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>

#include "../src/cpu/cpu_stages.hpp"
#include "pcp/compare.hpp"
#include "pcp/io.hpp"
#include "pcp/pipeline.hpp"
#include "pcp/voxel_key.hpp"

using namespace pcp;

static int g_failed = 0;
#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::printf("  FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            ++g_failed;                                                      \
        }                                                                    \
    } while (0)
#define NEAR(a, b) CHECK(std::fabs((a) - (b)) < 1e-5f)

static void test_crop() {
    Params p;
    std::vector<Point> in = {{0, 0, 0, 0},        {p.roi_min_x, 0, 0, 0},  // min is inclusive
                             {p.roi_max_x, 0, 0, 0},                     // max is exclusive
                             {0, 0, p.roi_max_z + 1, 0}, {0, p.roi_min_y - 1, 0, 0}};
    std::vector<Point> out;
    cpu::crop(in.data(), in.size(), p, out);
    CHECK(out.size() == 2);
}

static void test_voxel() {
    Params p;
    p.voxel_size = 1.0f;
    std::vector<Point> in = {
        {0.2f, 0.2f, 0.2f, 1.f}, {0.6f, 0.4f, 0.8f, 3.f},  // same voxel (0,0,0)
        {-0.5f, 0.5f, 0.5f, 5.f},                          // voxel (-1,0,0): floor, not truncate
        {1.5f, 0.5f, 0.5f, 7.f},                           // voxel (1,0,0)
    };
    std::vector<Point> out;
    cpu::voxel_downsample(in, p, out);
    CHECK(out.size() == 3);
    // Sorted by key, i.e. by x index first: -1, 0, 1.
    NEAR(out[0].x, -0.5f);
    NEAR(out[1].x, 0.4f);
    NEAR(out[1].y, 0.3f);
    NEAR(out[1].z, 0.5f);
    NEAR(out[1].intensity, 2.f);
    NEAR(out[2].x, 1.5f);

    int64_t ix, iy, iz;
    unpack_key(pack_key(-3, 7, -1), ix, iy, iz);
    CHECK(ix == -3 && iy == 7 && iz == -1);
}

static void test_ground_and_occupancy() {
    Params p;
    std::vector<Point> voxels;
    // Flat road at z = -1.73 over x, y in [0, 4).
    for (float x = 0.05f; x < 4.f; x += 0.1f)
        for (float y = 0.05f; y < 4.f; y += 0.1f) voxels.push_back({x, y, -1.73f, 0});
    const size_t n_road = voxels.size();
    // A 0.4 x 0.4 m pole on the road, 1 m tall.
    for (float x = 1.05f; x < 1.4f; x += 0.1f)
        for (float y = 1.05f; y < 1.4f; y += 0.1f)
            for (float z = -1.6f; z < -0.7f; z += 0.1f) voxels.push_back({x, y, z, 0});
    const size_t n_pole_end = voxels.size();
    // A floating sign with no road under it (cell min z = 0.5 > max_ground_z).
    voxels.push_back({-5.f, -5.f, 0.5f, 0});
    voxels.push_back({-5.f, -5.f, 0.55f, 0});

    std::vector<uint8_t> mask;
    cpu::remove_ground(voxels, p, mask);
    size_t road_ground = 0;
    for (size_t k = 0; k < n_road; ++k) road_ground += mask[k];
    CHECK(road_ground == n_road);
    size_t pole_ground = 0;
    for (size_t k = n_road; k < n_pole_end; ++k) pole_ground += mask[k];
    CHECK(pole_ground == 16);  // only the pole's bottom layer (z = -1.6) is within 0.15 m
    CHECK(mask[n_pole_end] == 0 && mask[n_pole_end + 1] == 0);

    std::vector<uint8_t> occ;
    GridSpec g;
    cpu::occupancy_grid(voxels, mask, p, occ, g);
    auto cell = [&](float x, float y) {
        return occ[grid_index(x, y, g.origin_x, g.origin_y, 1.f / g.cell, g.nx, g.ny)];
    };
    CHECK(cell(1.1f, 1.1f) == 1);   // pole
    CHECK(cell(3.0f, 3.0f) == 0);   // empty road
    CHECK(cell(-5.f, -5.f) == 1);   // sign: 2 points >= occ_min_points
}

static void test_io_roundtrip() {
    const std::string path = (std::filesystem::temp_directory_path() / "pcp_test.bin").string();
    std::vector<Point> pts = {{1, 2, 3, 0.5f}, {-4, 5, -6, 0.25f}};
    write_kitti_bin(path, pts);
    auto back = read_kitti_bin(path);
    CHECK(back.size() == 2);
    NEAR(back[1].z, -6.f);
    std::filesystem::remove(path);
}

static void test_cpu_matches_pcl() {
    auto pcl = make_pcl_pipeline(Params{});
    if (!pcl) {
        std::printf("  (skipped: built without PCL)\n");
        return;
    }
    // Random points around the sensor, ~50k.
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> ux(-45, 45), uy(-25, 25), uz(-2.6f, 1.2f);
    std::vector<Point> pts(50000);
    for (auto& q : pts) q = {ux(rng), uy(rng), uz(rng), 0.5f};
    FrameOutput a, b;
    make_cpu_pipeline(Params{})->process(pts.data(), pts.size(), a);
    pcl->process(pts.data(), pts.size(), b);
    const CompareResult r = compare(a, b, Params{}.voxel_size);
    std::printf("  cpu vs pcl: %s\n", r.summary().c_str());
    CHECK(r.ok());
}

int main() {
    const std::pair<const char*, void (*)()> tests[] = {
        {"crop", test_crop},
        {"voxel", test_voxel},
        {"ground + occupancy", test_ground_and_occupancy},
        {"io roundtrip", test_io_roundtrip},
        {"cpu matches pcl", test_cpu_matches_pcl},
    };
    for (const auto& [name, fn] : tests) {
        std::printf("%s\n", name);
        fn();
    }
    std::printf(g_failed ? "%d check(s) FAILED\n" : "all tests passed\n", g_failed);
    return g_failed ? 1 : 0;
}
