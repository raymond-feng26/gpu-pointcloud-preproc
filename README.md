# gpu-pointcloud-preproc

A LiDAR preprocessing pipeline in CUDA C++, benchmarked against plain C++ and
PCL, to answer one question: **when is it actually worth moving point cloud
preprocessing to the GPU?**

## Pipeline

| Stage | What it does |
|---|---|
| 1. Crop | Keep points inside an axis-aligned region of interest |
| 2. Voxel downsample | One centroid per occupied voxel (same grid as PCL `VoxelGrid`) |
| 3. Ground removal | Per 2D cell, points within a threshold of the cell's lowest point are ground |
| 4. Occupancy grid | 2D grid of cells containing enough non-ground points |

Three backends implement the same stages behind one interface
(`include/pcp/pipeline.hpp`):

- `cpu`: single-threaded C++, the correctness reference
- `pcl`: PCL `CropBox` + `VoxelGrid` for stages 1 and 2
- `gpu`: CUDA (Thrust, custom kernels, streams)

`pcp_check` verifies that any two backends agree frame by frame.

## Why bother

GPU preprocessing is not new: Autoware's
[`cuda_pointcloud_preprocessor`](https://autowarefoundation.github.io/autoware_universe/main/sensing/autoware_cuda_pointcloud_preprocessor/)
exists because CPU latency stopped scaling with modern high-resolution
LiDARs, and NVIDIA ships [cuPCL](https://github.com/NVIDIA-AI-IOT/cuPCL).
But a single filter on a single ~100k-point frame often gains little, because
the host-to-device copy eats the speedup.

So this project measures the crossover instead of assuming a speedup:

- latency per stage and end to end, across point counts from ~30k to ~500k
- what keeping the whole pipeline on the GPU (one copy in, a small grid out)
  buys compared with accelerating one filter

## Build

```bash
# CPU + PCL only (any machine)
cmake -S . -B build && cmake --build build -j

# With CUDA (needs nvcc; picks the local GPU's architecture)
cmake -S . -B build -DPCP_WITH_CUDA=ON && cmake --build build -j
```

PCL is optional (`sudo apt install libpcl-dev`, or `brew install pcl`).

## Quick start

```bash
./build/test_cpu                                         # unit tests
./build/gen_synthetic --out data/synthetic --frames 10   # ~120k-point frames
./build/pcp_check --data data/synthetic --a cpu --b pcl  # backends agree?
./build/pcp_bench --data data/synthetic --backend pcl    # per-stage latency
scripts/scaling.sh                                       # full scaling study
```

Real data: any directory of KITTI velodyne `.bin` files works with `--data`.

## Results

_To be filled in. Hardware, CUDA version, and per-stage latency tables go here._

## Status

- [x] CPU reference, PCL baseline, checker, benchmark, synthetic data
- [x] GPU stage 1 (crop)
- [ ] GPU stages 2 to 4 (see `docs/gpu_stages.md`)
- [ ] Scaling study
- [ ] Nsight-driven optimization
- [ ] Real sensor data
