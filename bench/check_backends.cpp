// Run two backends on every frame and compare their outputs.
//
//   pcp_check --data data/synthetic --a cpu --b gpu [--params configs/kitti.cfg]
//
// Exits non-zero if any frame differs beyond tolerance. Run this after every
// change to a GPU stage, before looking at any timing.
#include <cstdio>
#include <string>

#include "pcp/compare.hpp"
#include "pcp/io.hpp"
#include "pcp/pipeline.hpp"

using namespace pcp;

int main(int argc, char** argv) {
    std::string data, a = "cpu", b = "pcl", params_path;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string k = argv[i], v = argv[i + 1];
        if (k == "--data") data = v;
        else if (k == "--a") a = v;
        else if (k == "--b") b = v;
        else if (k == "--params") params_path = v;
        else { std::fprintf(stderr, "unknown option %s\n", k.c_str()); return 1; }
    }
    if (data.empty()) { std::fprintf(stderr, "--data is required\n"); return 1; }

    try {
        const Params p = params_path.empty() ? Params{} : load_params(params_path);
        const auto files = list_frames(data);
        size_t max_pts = 0;
        std::vector<std::vector<Point>> frames;
        for (const auto& f : files) {
            frames.push_back(read_kitti_bin(f));
            max_pts = std::max(max_pts, frames.back().size());
        }
        auto pa = make_pipeline(a, p, max_pts);
        auto pb = make_pipeline(b, p, max_pts);

        int failed = 0;
        for (size_t f = 0; f < frames.size(); ++f) {
            FrameOutput oa, ob;
            pa->process(frames[f].data(), frames[f].size(), oa);
            pb->process(frames[f].data(), frames[f].size(), ob);
            const CompareResult r = compare(oa, ob, p.voxel_size);
            const bool ok = r.ok();
            failed += !ok;
            std::printf("[%s] %s: %s\n", ok ? " ok " : "FAIL", files[f].c_str(),
                        r.summary().c_str());
        }
        std::printf("%s vs %s: %zu frames, %d failed\n", a.c_str(), b.c_str(), frames.size(),
                    failed);
        return failed ? 2 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
