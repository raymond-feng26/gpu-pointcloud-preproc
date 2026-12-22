# gpu-pointcloud-preproc

A LiDAR point cloud preprocessing pipeline in CUDA C++. It turns a raw scan
into a 2D occupancy grid in **0.29 ms per 123k-point frame** on an RTX 4090,
**36x faster** than single-threaded C++ and PCL baselines, with every frame
checked against a CPU reference.

## Pipeline

| Stage | What it does | GPU implementation |
|---|---|---|
| 1. Crop | Keep points inside a region of interest | `thrust::copy_if` |
| 2. Voxel downsample | One centroid per occupied 0.1 m voxel | 64-bit voxel key, `sort_by_key`, `reduce_by_key` |
| 3. Ground removal | Label points close to the lowest point of their 0.5 m cell | Custom kernels, atomic min per cell |
| 4. Occupancy grid | Mark 0.2 m cells with enough non-ground points | Custom kernels, atomic add per cell |

Three backends share one interface (`include/pcp/pipeline.hpp`):

- `cpu`: single-threaded C++, the correctness reference
- `pcl`: PCL `CropBox` and `VoxelGrid` for stages 1 and 2, the CPU code for 3 and 4
- `gpu`: CUDA

## Results

Test machine: RTX 4090, Xeon Platinum 8358P, CUDA 12.8, Ubuntu 24.04.
Synthetic LiDAR frames, median time per frame.

### Scaling with point count

| Points per frame | CPU (ms) | PCL (ms) | GPU (ms) | Speedup vs. faster baseline |
|---|---|---|---|---|
| 31k | 3.75 | 3.01 | 0.196 | 15x |
| 123k | 10.28 | 10.39 | 0.286 | 36x |
| 246k | 16.97 | 17.89 | 0.377 | 45x |
| 492k | 25.70 | 30.94 | 0.586 | 44x |

I expected small frames to favor the CPU, because the copy to the GPU would
cancel out the speedup. That did not happen in this range: the GPU is already
15x faster at 31k points.

### Optimization

The first correct version took 0.61 ms per 123k-point frame. Profiling it with
Nsight Systems showed that GPU kernels ran for only about 12% of the frame. The
rest was data transfer, memory allocation, and synchronization, so that is what
I optimized.

| Version | Commit | Median (ms) | Saved (ms) |
|---|---|---|---|
| First correct version | `3db2e47` | 0.613 | |
| Copy back only the occupancy grid | `368d69a` | 0.517 | 0.096 |
| Pin the input buffers | `7d02685` | 0.414 | 0.103 |
| Preallocate Thrust's temporary memory | `d83532d` | **0.272** | 0.142 |

Each number is the average of four runs of 500 frames, all on the same machine.
Overall latency dropped by 56%, and p95 latency dropped from 0.70 ms to 0.28 ms.

- **Copy back only the occupancy grid.** The voxels and the ground mask are
  needed to check correctness, not by a planner. `Params::copy_debug` turns
  them on for `pcp_check` and off for `pcp_bench`.
- **Pin the input buffers.** The driver has to stage ordinary host memory
  through its own pinned buffer. Registering the input with `cudaHostRegister`
  removes that extra copy. The upload now runs at about 24.6 GB/s, close to the
  practical limit of PCIe 4.0 x16.
- **Preallocate Thrust's temporary memory.** Thrust was calling `cudaMalloc`
  three times per frame for scratch space. A small arena allocator, reset at the
  start of each frame, replaces those calls. `cudaMalloc` calls in a 55-frame
  run went from 176 to 12, and voxel downsampling went from 0.25 to 0.11 ms.

### Correctness

`pcp_check` runs two backends on the same frames and compares every voxel,
ground label, and grid cell. CPU and GPU agree on all 10 synthetic test frames:
no mismatched voxels, labels, or cells, and a largest centroid difference of
about 2e-6 m, which comes from summing in `float` instead of `double`.

### Limitations

- Results so far are on synthetic frames, not recorded sensor data.
- Both baselines are single-threaded. A multithreaded CPU version would narrow
  the gap.
- The RTX 4090 is a desktop GPU. An embedded GPU such as a Jetson would be
  slower.
- GPU times come from CUDA events and CPU times from `std::chrono`. GPU times
  include both transfers. Pinning the buffers is a one-time setup cost and is
  not included.

## Build

Requires CMake 3.18+ and a C++17 compiler. PCL is optional
(`sudo apt install libpcl-dev`).

```bash
# CPU and PCL only
cmake -S . -B build && cmake --build build -j

# With CUDA: 89 = RTX 40 series, 86 = RTX 30 series
cmake -S . -B build -DPCP_WITH_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build -j
```

## Run

```bash
./build/test_cpu                                          # unit tests
./build/gen_synthetic --out data/synthetic --frames 10    # ~123k points per frame
./build/pcp_check --data data/synthetic --a cpu --b gpu   # do the backends agree?
./build/pcp_bench --data data/synthetic --backend gpu     # time per stage
scripts/scaling.sh                                        # full scaling study
```

`--data` accepts any directory of KITTI velodyne `.bin` files. Parameters such
as voxel size and region of interest are in `configs/kitti.cfg` and can be
passed with `--params`.

## Related work

GPU point cloud preprocessing is an established technique. See Autoware's
[`autoware_cuda_pointcloud_preprocessor`](https://autowarefoundation.github.io/autoware_universe/main/sensing/autoware_cuda_pointcloud_preprocessor)
and NVIDIA's [cuPCL](https://github.com/NVIDIA-AI-IOT/cuPCL).