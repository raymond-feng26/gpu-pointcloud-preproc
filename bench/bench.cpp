// Per-stage latency of one backend over a directory of frames.
//
//   pcp_bench --data data/synthetic --backend cpu [--params configs/kitti.cfg]
//             [--warmup 5] [--iters 50] [--stack 1] [--csv results/cpu.csv]
//
// --stack k concatenates k consecutive frames into one input. Use it for the
// scaling study: GPU speedup depends heavily on how many points a frame has.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "pcp/io.hpp"
#include "pcp/pipeline.hpp"

using namespace pcp;

namespace {

struct Stats {
    double mean, p50, p95;
};
Stats stats(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    double s = 0;
    for (double x : v) s += x;
    auto pct = [&](double q) { return v[std::min(v.size() - 1, size_t(q * v.size()))]; };
    return {s / v.size(), pct(0.5), pct(0.95)};
}

}  // namespace

int main(int argc, char** argv) {
    std::string data, backend = "cpu", params_path, csv;
    int warmup = 5, iters = 50, stack = 1;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string k = argv[i], v = argv[i + 1];
        if (k == "--data") data = v;
        else if (k == "--backend") backend = v;
        else if (k == "--params") params_path = v;
        else if (k == "--warmup") warmup = std::atoi(v.c_str());
        else if (k == "--iters") iters = std::atoi(v.c_str());
        else if (k == "--stack") stack = std::max(1, std::atoi(v.c_str()));
        else if (k == "--csv") csv = v;
        else { std::fprintf(stderr, "unknown option %s\n", k.c_str()); return 1; }
    }
    if (data.empty()) { std::fprintf(stderr, "--data is required\n"); return 1; }

    try {
        Params p = params_path.empty() ? Params{} : load_params(params_path);
        p.copy_debug = false;
        const auto files = list_frames(data);

        // Load everything up front so disk I/O is never timed.
        std::vector<std::vector<Point>> frames;
        for (size_t f = 0; f + stack <= files.size(); f += stack) {
            std::vector<Point> merged;
            for (int s = 0; s < stack; ++s) {
                auto pts = read_kitti_bin(files[f + s]);
                merged.insert(merged.end(), pts.begin(), pts.end());
            }
            frames.push_back(std::move(merged));
        }
        if (frames.empty()) throw std::runtime_error("fewer frames than --stack");
        size_t max_pts = 0, sum_pts = 0;
        for (auto& fr : frames) { max_pts = std::max(max_pts, fr.size()); sum_pts += fr.size(); }

        auto pl = make_pipeline(backend, p, max_pts);
        for (auto& fr : frames) pl->register_input(fr.data(), fr.size());
        FrameOutput out;
        for (int i = 0; i < warmup; ++i) {
            const auto& fr = frames[i % frames.size()];
            pl->process(fr.data(), fr.size(), out);
        }

        std::vector<double> h2d, crop, voxel, ground, occ, d2h, total;
        size_t sum_vox = 0;
        for (int i = 0; i < iters; ++i) {
            const auto& fr = frames[i % frames.size()];
            StageTimes t;
            pl->process(fr.data(), fr.size(), out, &t);
            h2d.push_back(t.h2d); crop.push_back(t.crop); voxel.push_back(t.voxel);
            ground.push_back(t.ground); occ.push_back(t.occupancy); d2h.push_back(t.d2h);
            total.push_back(t.total());
            sum_vox += out.voxels.size();
        }

        const double avg_pts = double(sum_pts) / frames.size();
        std::printf("backend %s | %zu frames (stack %d), avg %.0f points -> avg %.0f voxels\n",
                    pl->name().c_str(), frames.size(), stack, avg_pts, double(sum_vox) / iters);
        std::printf("%-10s %9s %9s %9s\n", "stage", "mean ms", "p50 ms", "p95 ms");
        const std::pair<const char*, std::vector<double>*> rows[] = {
            {"h2d/input", &h2d}, {"crop", &crop}, {"voxel", &voxel}, {"ground", &ground},
            {"occupancy", &occ}, {"d2h", &d2h}, {"TOTAL", &total}};
        std::ofstream out_csv;
        if (!csv.empty()) {
            out_csv.open(csv);
            out_csv << "backend,stack,avg_points,stage,mean_ms,p50_ms,p95_ms\n";
        }
        for (const auto& [label, v] : rows) {
            const Stats s = stats(*v);
            std::printf("%-10s %9.3f %9.3f %9.3f\n", label, s.mean, s.p50, s.p95);
            if (out_csv)
                out_csv << pl->name() << ',' << stack << ',' << avg_pts << ',' << label << ','
                        << s.mean << ',' << s.p50 << ',' << s.p95 << '\n';
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
