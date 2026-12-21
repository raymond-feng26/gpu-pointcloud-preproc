// Generate LiDAR-like frames without any real data.
// Casts one ray per (beam, azimuth) from a sensor 1.73 m above a flat road
// (KITTI geometry) against the ground plane and a set of boxes (cars, walls,
// poles), so point density falls off with range the way a real scan does.
//
//   gen_synthetic --out data/synthetic --frames 20 --beams 64 --azimuth 2048
//
// 64 x 2048 gives ~120k points per frame, close to a KITTI HDL-64 scan.
// Raise --beams / --azimuth to emulate denser sensors for the scaling study.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "pcp/io.hpp"

using pcp::Point;

namespace {

struct Box {
    float lo[3], hi[3];
};

constexpr float kSensorHeight = 1.73f;
constexpr float kMaxRange = 80.f;
constexpr float kPi = 3.14159265358979f;

// Slab test: distance along the ray to the box, or +inf if missed.
float hit_box(const float o[3], const float d[3], const Box& b) {
    float t0 = 0.f, t1 = kMaxRange;
    for (int a = 0; a < 3; ++a) {
        if (std::fabs(d[a]) < 1e-9f) {
            if (o[a] < b.lo[a] || o[a] > b.hi[a]) return INFINITY;
            continue;
        }
        float ta = (b.lo[a] - o[a]) / d[a], tb = (b.hi[a] - o[a]) / d[a];
        if (ta > tb) std::swap(ta, tb);
        t0 = std::max(t0, ta);
        t1 = std::min(t1, tb);
        if (t0 > t1) return INFINITY;
    }
    return t0 > 0.f ? t0 : INFINITY;
}

std::vector<Box> make_scene(std::mt19937& rng) {
    std::uniform_real_distribution<float> u(0.f, 1.f);
    const float g = -kSensorHeight;  // ground z in the sensor frame
    std::vector<Box> boxes;
    // Buildings / walls on both sides of the road.
    boxes.push_back({{-60, 9, g}, {60, 10, g + 6}});
    boxes.push_back({{-60, -11, g}, {60, -10, g + 6}});
    // Parked and moving cars: about 4.2 x 1.8 x 1.5 m.
    for (int i = 0; i < 14; ++i) {
        float cx = -45.f + 90.f * u(rng);
        float cy = (u(rng) < 0.5f ? -1.f : 1.f) * (2.f + 5.5f * u(rng));
        if (std::fabs(cx) < 5.f && std::fabs(cy) < 3.f) continue;  // not on the sensor
        boxes.push_back({{cx - 2.1f, cy - 0.9f, g}, {cx + 2.1f, cy + 0.9f, g + 1.5f}});
    }
    // Poles and trees.
    for (int i = 0; i < 20; ++i) {
        float cx = -50.f + 100.f * u(rng);
        float cy = (u(rng) < 0.5f ? -1.f : 1.f) * 8.5f;
        boxes.push_back({{cx - 0.15f, cy - 0.15f, g}, {cx + 0.15f, cy + 0.15f, g + 4.f}});
    }
    return boxes;
}

}  // namespace

int main(int argc, char** argv) {
    std::string out = "data/synthetic";
    int frames = 10, beams = 64, azimuth = 2048;
    unsigned seed = 1;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string k = argv[i], v = argv[i + 1];
        if (k == "--out") out = v;
        else if (k == "--frames") frames = std::atoi(v.c_str());
        else if (k == "--beams") beams = std::atoi(v.c_str());
        else if (k == "--azimuth") azimuth = std::atoi(v.c_str());
        else if (k == "--seed") seed = unsigned(std::atoi(v.c_str()));
        else { std::fprintf(stderr, "unknown option %s\n", k.c_str()); return 1; }
    }
    std::filesystem::create_directories(out);
    std::mt19937 rng(seed);
    std::normal_distribution<float> noise(0.f, 0.02f);  // ~2 cm range noise
    std::uniform_real_distribution<float> u(0.f, 1.f);

    const std::vector<Box> boxes = make_scene(rng);
    for (int f = 0; f < frames; ++f) {
        // Drive forward 1 m per frame: shift the sensor along x.
        const float o[3] = {float(f) * 1.0f - 0.5f * frames, 0.f, 0.f};
        std::vector<Point> pts;
        pts.reserve(size_t(beams) * azimuth);
        for (int b = 0; b < beams; ++b) {
            // HDL-64-like vertical field of view: -24.8 to +2 degrees.
            const float el = (-24.8f + 26.8f * b / std::max(1, beams - 1)) * kPi / 180.f;
            for (int a = 0; a < azimuth; ++a) {
                const float az = 2.f * kPi * a / azimuth;
                const float d[3] = {std::cos(el) * std::cos(az), std::cos(el) * std::sin(az),
                                    std::sin(el)};
                float t = INFINITY;
                if (d[2] < -1e-6f) t = -kSensorHeight / d[2];  // ground plane
                for (const Box& bx : boxes) t = std::min(t, hit_box(o, d, bx));
                if (!(t < kMaxRange)) continue;
                if (u(rng) < 0.05f) continue;  // dropped returns
                t += noise(rng);
                // Points are stored in the sensor frame (relative to o).
                pts.push_back({d[0] * t, d[1] * t, d[2] * t, u(rng)});
            }
        }
        char name[64];
        std::snprintf(name, sizeof name, "/%06d.bin", f);
        pcp::write_kitti_bin(out + name, pts);
        std::printf("%s%s: %zu points\n", out.c_str(), name, pts.size());
    }
    return 0;
}
