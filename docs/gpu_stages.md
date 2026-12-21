# GPU stages: what to build, in order

Stage 1 (crop) in `src/gpu/gpu_pipeline.cu` is done as a reference for the
patterns. Stages 2 to 4 are yours. After each one, run

```
./build/pcp_check --data data/synthetic --a cpu --b gpu
```

and only move on when every frame says `ok`. Correctness first, timing later.

To make `pcp_check` usable before all stages exist, you can temporarily fill
the later outputs with placeholders, or move the `throw` further down as you go.

## Stage 2: voxel downsampling

Goal: the same output as `cpu::voxel_downsample`, sorted by `voxel_key()`.

Hints, in the order you'll need them:

1. Every point needs its voxel key. `voxel_key()` in `voxel_key.hpp` is
   already `__host__ __device__`, so you can call it from a kernel or a
   Thrust functor unchanged.
2. Points in the same voxel need to end up next to each other. Which Thrust
   algorithm reorders one array by the values of another?
3. Once they are adjacent, you need one sum per run of equal keys. Look at
   `thrust::reduce_by_key`. What type do you reduce? A `Point` alone is not
   enough to compute a mean.
4. Divide by the count to get the centroid.
5. `reduce_by_key` returns where its outputs end. That is how you learn
   `n_voxels`.

Things that will bite:
- Your sums are `float`, the CPU's are `double`. The checker tolerates
  1e-3 m, so this is fine; just don't be surprised by 1e-6 differences.
- Thrust allocates temporary memory inside `sort_by_key` on every call. That
  is a hidden `cudaMalloc` per frame. Leave it for now; it is a good
  optimization to find with Nsight later.

## Stage 3: ground removal

Two passes over the voxels, same as the CPU version.

1. Per-cell minimum z. Many voxels share a cell, so threads collide. CUDA has
   `atomicMin` for integers but not for floats. Two ways around it:
   an `atomicCAS` loop, or mapping floats to integers in a way that keeps
   their order (search "order-preserving float to int" and think about what
   happens to negative numbers, since ground z is negative here).
2. The mask. Each voxel compares its z with its cell's minimum.

Remember to reset the per-cell minimums to +infinity every frame
(`cudaMemsetAsync` sets bytes, so think about whether it can do that).
Pass 1 already computes every voxel's cell index; keeping it saves work in
pass 2.

## Stage 4: occupancy grid

1. Zero the counts (`cudaMemsetAsync` works here, why?).
2. One thread per non-ground voxel, `atomicAdd` into its cell.
3. Threshold the counts into the 0/1 grid.

Could step 2 run inside one of the stage 3 kernels instead? Try it after
everything is correct, and measure.

## D2H and output

Copy back the voxels, the mask and the grid, and set
`out.occ_grid = make_grid(p_, p_.occ_cell_size)`. Then move the `throw`
out of the way and check that the event timing block runs.

## After it is correct: optimization ideas for the Nsight phase

Profile with `nsys profile ./build/pcp_bench --data ... --backend gpu` and
let the timeline tell you which of these matters. Record the before/after
numbers for each one you try; that table is the core of the write-up.

- Pinned host memory for the input (`cudaMallocHost`).
- Preallocated temporary storage (CUB's `DeviceRadixSort` with your own
  buffer) instead of Thrust's per-call allocation.
- Sort 8-byte keys with a 4-byte index payload instead of moving 16-byte
  points, then gather.
- Fuse crop and key computation into one kernel.
- Two frames in flight on two streams so frame k+1's copy overlaps frame
  k's compute. This needs pinned memory to actually overlap.
- Copy back only the occupancy grid (what a planner needs).
