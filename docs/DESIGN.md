# Design Notes

## Background

Coursework for NTU CSIE's Parallel Programming course, Assignment 5 (Fall
2025): a brute-force N-body gravity simulation of an imitation Milky Way
dataset, run on two AMD GPUs via ROCm/HIP. The assignment explicitly does
not require Barnes-Hut — direct O(n²) or an equivalent spatial-partitioning
scheme is enough.

The simulation answers three questions about a single scenario (a set of
bodies, one designated "planet," one "asteroid," and zero or more "gravity
device" bodies whose mass fluctuates over time):

1. If the gravity devices didn't exist, what's the closest the asteroid
   ever gets to the planet?
2. With the gravity devices active, does the asteroid actually hit the
   planet, and at which time step?
3. If it does hit, is there a single gravity device that — destroyed by a
   missile launched at step 0 — prevents the hit, and if there are several
   candidates, which one is cheapest to destroy?

Update rule each step: compute pairwise gravitational acceleration on every
body (with a softening factor to avoid blowups at close range), update
velocities, then positions. 200,000 steps per scenario, run once per
question above (three full simulations, run pairwise-per-device again for
question 3).

## Scope

This repo ships only `src/nbody.cpp` (renamed from the submitted `hw5.cpp`)
— the file graded for this assignment, confirmed byte-identical to the
actual submission archive. Everything else from the course is left out
on purpose:

- The course's sequential CPU reference (`nbody.cc`) and its `Makefile` —
  porting/optimization target, not original work.
- `testcases/` — the graded input scenarios and their expected outputs.
  Publishing these alongside a working solution would hand future students
  in the same course an answer key.
- `validate.py` and `parse.py` — the course's grading/parsing scripts
  (`parse.py` is a third-party library, not student code).
- The assignment spec and slides — described here in prose instead.

No build system is included; the actual build command (see the README) is
short enough to state directly, and the Makefile's only content was
`hipcc`'s flags and an AMD-specific `--offload-arch`.

## Architecture

![Architecture](architecture.svg)

`main()` never runs the three questions as one simulation with three
readouts — it runs genuinely different simulations, because Problem 1
zeroes out the gravity devices' mass and Problem 2/3 don't. The two GPUs
are used to overlap independent work rather than to split a single
simulation in half:

- **GPU 0** runs Problem 1 (no gravity devices) on its own HIP stream.
- **GPU 1** runs Problem 2 (gravity devices active) on its own stream,
  concurrently with GPU 0. Every 1,000 steps, the host copies back GPU 1's
  hit-step flag; once a collision is detected, GPU 1's simulation loop is
  skipped for the remaining steps (GPU 0's is not, since Problem 1 never
  "hits").
- **Problem 3** only runs if Problem 2 found a collision. It re-simulates
  once per gravity device with that device's mass forced to zero, testing
  devices two at a time — one on GPU 0, one on GPU 1 — with the same
  early-exit-on-collision logic, then keeps the lowest-cost device across
  all pairs that *didn't* collide.

Each GPU's memory (positions, velocities, masses, per-step scratch buffers,
cell-list buffers) is allocated once at startup and reused across all three
problems/device tests via `hipMemcpy`, rather than reallocated per
simulation.

## Force kernel: two paths by problem size

![Force kernel dispatch](force-kernels.svg)

`run_step_gpu()` picks between two force kernels per call, based on `n`
(body count), not on which problem is running:

- **n < 400** — `compute_accelerations`: classic shared-memory-tiled
  all-pairs O(n²). Each block cooperatively loads a tile of `blockDim.x`
  bodies' positions/mass/device-flag into shared memory, and every thread
  in the block sweeps that tile before the next tile loads. This trades
  redundant global-memory reads (every thread would otherwise re-fetch
  every other body) for one shared read per tile per block.
- **n ≥ 400** — a 4-kernel O(n) spatial cell list: bodies are bucketed into
  a fixed 20×20×20 grid (`assign_particles_to_cells`), a device-side
  prefix sum turns per-cell counts into offsets (`block_inclusive_scan` +
  friends, with a Hillis-Steele fallback if the block-scan buffers weren't
  allocated), particle indices are scattered into per-cell contiguous runs
  (`build_cell_particle_lists`), and each body then sums forces only from
  its 27 neighboring cells (`compute_accelerations_celllist_fused`) instead
  of all n bodies.

Both paths feed the same fused `update_velocity_position` kernel, which
applies the acceleration to velocity and the new velocity to position in
one launch rather than two.

The `n < 400` / `n ≥ 400` split is a real complexity trade: tiling is
O(n²) but has no cell-management overhead, so it wins at small n; the cell
list is O(n) but only pays off once its per-step setup cost (four kernel
launches plus a prefix sum) is amortized by having enough bodies per cell.
400 was chosen empirically for this dataset's density, not derived from a
closed-form crossover point.

## Known rough edges

Documented here rather than fixed, since the graded code is left as
submitted:

- **Barnes-Hut scaffolding is dead code.** `OctreeNode`, the `bh_param`
  namespace (`theta`, `max_nodes`), and `compute_accelerations_bh` are all
  defined but never launched from anywhere in `run_step_gpu()` or
  `main()`. `compute_accelerations_bh` itself is also a stub — its body is
  a direct O(n²) sum with a `// TODO: Implement full Barnes-Hut tree
  traversal` comment, never a real tree traversal. It reads as an
  abandoned optimization attempt (the assignment explicitly didn't require
  Barnes-Hut) left in the final submission.
- **The cell list's bounding box is hardcoded, not measured.** A
  `compute_bounding_box` kernel exists — a proper shared-memory min/max
  reduction over all bodies' positions — but is never called. The cell
  list instead always uses a fixed `bound = 1e15` meters and `grid_dim =
  20`, regardless of how tightly the actual scenario's bodies cluster.
  For a dataset much smaller than 1e15 m across, most of the 8,000 cells
  would sit empty and the ones near the origin would be coarser than
  necessary — functionally correct (every occupied cell still checks its
  27 neighbors), just not adaptive to the input.

## From naive to the final design

Two earlier versions survive alongside the final `hw5.cpp` on disk, 36
seconds apart on Nov 15 (the final version is dated Nov 23). Neither is
shipped in this repo — narrated here instead:

**`hw5_new.cpp`** (earliest): no `hipSetDevice` call at all — implicit
single default device. All three problems run fully sequentially, each
with the naive O(n²) kernel below (no shared-memory tiling):

```cpp
__global__ void compute_accelerations(int n, const double *qx, ...)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int j = 0; j < n; j++) {
        if (j == i) continue;
        // ... direct global-memory read of body j, every thread, every j
    }
}
```

**`hw5_backup.cpp`**: adds GPU-count detection (`hipGetDeviceCount`) and
places Problem 2 on GPU 1 "if available" — but the three problems are
still run one after another (`run_simulation_gpu()` called three times in
sequence), not concurrently. The force kernel is still the untiled version
above.

**Final `hw5.cpp`**: the two independent problems move onto separate HIP
streams and run concurrently rather than sequentially; the force kernel
gains shared-memory tiling for small n and the O(n) cell list for large n;
velocity/position updates get fused into one kernel; and the two-decimal
device sweep for Problem 3 reuses the same dual-stream structure as
Problems 1/2.

## Report answers (context, not reproduced verbatim)

The submitted report also answers two hypothetical questions the code
itself doesn't implement:

- **With 4 GPUs instead of 2**: batch the Problem 3 device sweep four at a
  time instead of pairwise (roughly a further 2x on that phase), and for
  Problems 1/2 explore spatial domain decomposition — partition the n
  bodies into 4 spatial regions across GPUs with halo exchange for
  cross-region forces.
- **With 5 gravity devices**: all 5 still need independent full
  simulations. Zeroing a different device's mass changes the gravitational
  field for every subsequent step, and the trajectories are chaotic enough
  that one simulation's outcome can't be inferred from another's.

## No build system, no test harness

Per this repo's convention: no Makefile, no CI. The build command is
short enough to state directly (see the README), and testing requires the
course's private, expected-output-bearing test cases, which aren't
included.
