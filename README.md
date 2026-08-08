# HIP N-Body Simulator

A brute-force gravitational N-body simulator for AMD GPUs (ROCm/HIP), built
for a Milky-Way-like dataset of planets, an asteroid, and mass-fluctuating
"gravity devices." It runs three related 200,000-step simulations — closest
approach with no devices, whether the asteroid actually hits the planet with
devices active, and which single device to destroy to prevent that — split
across two GPUs running concurrently.

![Dual-GPU simulation pipeline](docs/architecture.svg)

## Highlights

- Two GPUs run genuinely different simulations concurrently on separate HIP
  streams rather than splitting one simulation in half, with periodic
  early-exit once a collision is detected — see
  [DESIGN.md's Architecture section](docs/DESIGN.md#architecture).
- The per-step force kernel adaptively switches between shared-memory-tiled
  O(n²) all-pairs and an O(n) spatial cell list depending on body count —
  [DESIGN.md's force-kernel section](docs/DESIGN.md#force-kernel-two-paths-by-problem-size)
  has the full breakdown, including the 4-kernel device-side prefix-sum
  pipeline that builds the cell list.
- Two real dead-code paths ship in the final submission — a full Barnes-Hut
  octree structure that's never launched, and a bounding-box kernel replaced
  by a hardcoded grid extent — documented honestly rather than cleaned up;
  see [Known rough edges](docs/DESIGN.md#known-rough-edges).
- Two earlier, unshipped iterations on disk trace the design from a single
  implicit GPU with a naive kernel to the final concurrent, adaptive
  version — see [DESIGN.md](docs/DESIGN.md#from-naive-to-the-final-design).

## Build

```
hipcc -std=c++14 -O3 --offload-arch=gfx908 -o nbody src/nbody.cpp
```

Requires ROCm/HIP and two AMD GPUs (targets `gfx908`, e.g. MI100). No CPU
fallback.

## Run

```
srun -t 00:10:00 ./nbody input_file output_file
```

Input/output formats and full assignment context are described in
[docs/DESIGN.md](docs/DESIGN.md).
