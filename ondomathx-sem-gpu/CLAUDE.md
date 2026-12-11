# ondomathx-sem-gpu

f32 GPU kernels (CubeCL 0.11.4) for `ondomathx-sem`: element products of
isotropic elasticity and acoustics, and the leapfrog update. Started
2026-12-02. `ondomathx-sem` (CPU, f64) stays the reference and does all the
setup.

## Decisions (2026-12-02)

- **Own workspace**: the root `Cargo.toml` excludes this crate, so that
  CubeCL/wgpu stay out of the main builds and `Cargo.lock`. Stable Rust.
  Backends by feature: `metal` (default, Apple GPUs), `wgpu`, `cuda`, `cpu`.
- **Scope**: Q1 hexahedra only (straight edges, no deformation attached;
  affine accepted as a special case), coefficients constant by element, f32
  throughout, orders 2 and up (tested 3, 4, 6, 7). Two physics (`Physics`):
  elasticity (`GpuSpace::elastic`, λ, μ by element, 3 components) and
  acoustics (`GpuSpace::acoustic`, ρ by element, 1 component).
  `GpuSpace` panics on Q2 or mapped elements, checks that every node is the
  image of the trilinear map of the corners, and that an element's shared
  memory fits the device (elasticity at order 8 does not: 35 KB > 32 KB).
- **One storage strategy, the CPU's**: one copy of each node per element,
  then the shared-DoF sum. An "assembled" layout (one value per distinct
  node, K·u ending with atomic additions) was measured 17–27 % faster per
  step and rejected: two strategies to maintain.
- **Vocabulary**: `F = ∂x/∂ξ` the deformation gradient, `J = det F` the
  Jacobian (mechanics). (`ondomathx-sem` calls `F` "Jacobian", `det J`;
  `ondomathx-mesh` names it `grad_def`.)
- **Geometry recomputed, nothing stored per point** (`src/geometry.rs`): per
  element the 21 coefficients `b₁ b₂ b₃ c₁ c₂ c₃ d` of
  `x(ξ) = a + Σ b_r ξ_r + c₁ξ₂ξ₃ + c₂ξ₁ξ₃ + c₃ξ₁ξ₂ + d ξ₁ξ₂ξ₃` on `[0, 1]³`
  (the minimum for `F`: the map up to translation), computed in f64 from the
  8 corners, then f32 (no f32 cancellation of absolute coordinates). At each
  point: the columns of `F`, `g_r = f_{r+1} × f_{r+2}` (rows of `J F⁻¹`),
  `J = f₁·g₁`. Storing `F`-entries as `Q_{0,1,1}`-type functions (36
  numbers) or `J` in `Q₂` (27) is exact but redundant and saves nothing.
- **Everything from public API**: corners from `Space::sample`, copies of each
  distinct node from `Space::continuous_map` (added for this, storage order),
  points and weights from `points_1d` / `weights_1d`, `D` from lobatto's
  `derivative_matrix_dyn`, inverse mass from `InverseMass::diagonal`.
- **Order a compile-time kernel parameter** (`#[comptime] n`, loops unrolled):
  one source, specialised per order.
- **One element per cube (workgroup)**: 2–8 elements per cube were slower in
  every case measured (orders 3–7); the option was removed.
- **Two thread layouts, the default chosen per physics** (`src/layout.rs`,
  `Variant`, `GpuSpace::default_variant`; the others stay available through
  `mlt_local_with` for comparisons):
  - **per node** (`n³` threads, `D` from shared memory): the default for
    **elasticity**, and for acoustics at order 3;
  - **per line** (`n²` threads, whole 1D operators, each value read once for
    `n` outputs), with **hard-coded sweeps** when they exist: the default for
    **acoustics** from order 4.
  Why: shared memory per element is `12·n³` floats for elasticity (3
  components, 9 gradients) and `4·n³` for acoustics. With elasticity's, a
  core holds very few workgroups, and a per-line workgroup (25–64 threads)
  leaves it mostly idle; the per-node one has 125–512 threads. With
  acoustics', many per-line workgroups fit, and their data reuse and
  hard-coded constants pay. (Consistent with every measurement; not proven
  by a hardware occupancy count.) Hard-coded constants need the per-line
  layout: in the per-node layout the threads of a group work on different
  rows of `D`.
- **Code generators in `tools/`** (convention shared with TetriX and
  lobatto, 2026-12-02): development tools, out of `src/` and `examples/`,
  declared as `[[bin]]` with `path = "tools/…"` (a generator is a program,
  not an example; `publish = false`, so never installed from crates.io).
- **Hard-coded sweeps** (`src/sweep_hc.rs`), **generated** by
  `tools/gen_sweep_hc.rs` (`cargo run --bin gen_sweep_hc > src/sweep_hc.rs`) from lobatto's matrix
  (lobatto stays the source of the 1D data), for 4, 5, 7 and 8 points: f32
  literals, the antisymmetry `D[n−1−i][n−1−j] = −D[i][j]` (even/odd split:
  rows `i`, `n−1−i` together), zeros skipped. Could move into lobatto (a
  `cubecl` feature); not decided — to be measured on an NVIDIA GPU first.
- **Leapfrog in its increment form** (2026-12-02, both GPU crates): the
  state is `u` (per copy) and `w = uⁿ − uⁿ⁻¹` (per distinct node),
  `wⁿ⁺¹ = wⁿ + Δⁿ`, `uⁿ⁺¹ = uⁿ + wⁿ⁺¹`, instead of `2uⁿ − uⁿ⁻¹ + Δⁿ`: the same
  iterates in exact arithmetic and the same cost, but in f32 `w` keeps its
  own precision. On TetriX's heart (8 491 steps) the drift from f64 fell
  from 1.1·10⁻² to 6·10⁻⁶ (see `ondomathx-tetrix-gpu/CLAUDE.md`); here
  `u(T)` vs the CPU 2.1 → 1.5·10⁻⁶ (elastic, order 4), 2.6 → 1.0·10⁻⁶
  (acoustic, order 6); the cube example's snapshots 5.6·10⁻⁸–1.7·10⁻⁶.
- **Fused sum + update** (`src/update.rs`), one thread per distinct node,
  copy indices read once, any number of components. (On the CPU the same
  fusion is slower than two passes; on the GPU one pass is the natural
  form.) It runs at the memory bandwidth (~210 GB/s); the only saving left
  inside this design: read the source only where and when it is nonzero
  (~7 % of the step).

## Results (M4 Pro, 20 GPU cores, Metal via wgpu; CPU 10 threads; mains)

`examples/bench.rs`, 20³ general Q1 hexahedra (`q1_test_cube`),
coefficients by label, T = 1. K·u in ms; **bold** = default layout.

| K·u | order 3 | order 4 | order 6 | order 7 |
|---|---|---|---|---|
| acoustic CPU f64 | 0.447 | 0.800 | 2.397 | 3.829 |
| acoustic per node | **0.053** | 0.108 | 0.357 | 0.430 |
| acoustic per line, table | 0.053 | 0.068 | 0.187 | 0.245 |
| acoustic per line, hard-coded | 0.051 | **0.059** | **0.153** | **0.213** |
| elastic CPU f64 | 1.011 | 2.218 | 6.229 | 10.655 |
| elastic per node | **0.065** | **0.183** | **0.694** | **1.052** |
| elastic per line, table | 0.105 | 0.185 | 0.911 | 1.459 |
| elastic per line, hard-coded | 0.096 | 0.179 | 0.760 | 1.341 |

| full step (default layout) | order 3 | order 4 | order 6 | order 7 |
|---|---|---|---|---|
| acoustic CPU / GPU (ms) | 0.89 / 0.23 | 1.25 / 0.23 | 3.34 / 0.51 | 5.23 / 0.72 |
| elastic CPU / GPU (ms) | 1.58 / 0.25 | 3.41 / 0.50 | 9.11 / 1.50 | 15.03 / 2.24 |
| u(T) GPU vs CPU | ≤ 1.3·10⁻⁶ | ≤ 2.1·10⁻⁶ | ≤ 4.6·10⁻⁶ | ≤ 8.3·10⁻⁶ |

- The fused update is about half the step or more (all of it bandwidth).
- Run-to-run variation: K·u ~1 %, update up to ~15 %; acoustic order 3
  layouts are within noise of each other.
- A bug found at order 3 (fixed): the per-line kernel loaded the 21
  coefficients with "thread t loads coefficient t", but has only 16 threads
  for 4 points; now loaded in steps of n².

## Examples

- `examples/elastic_wave_cube.rs`: the GPU version of `ondomathx-sem`'s
  example (same problem, 20³, order 4, T = 1, same binary `.vtk` snapshots
  through sem's `VtkWriter`; output in `out/`, git-ignored). An untimed
  warm-up step absorbs the kernels' compilation (first launch); the queued
  steps are waited for before a snapshot is timed. 2026-12-02, mains: 428
  steps in 0.31 s, of which 0.09 s of output (10 snapshots, 653 MB), against
  1.63 s for the CPU example; snapshots equal to the CPU ones to
  1.2·10⁻⁷–1.9·10⁻⁶ (relative L2, ParaView's reader).
- Scaling of the GPU loop with the mesh (the same problem without output, a
  temporary version of the example, not kept), 2026-12-02, mains:

  | n | elements | dofs | steps | GPU loop (s) | ms/step | ns/(dof·step) |
  |---|---|---|---|---|---|---|
  | 5 | 125 | 27 783 | 107 | 0.006 | 0.057 | 2.04 |
  | 10 | 1 000 | 206 763 | 214 | 0.029 | 0.134 | 0.65 |
  | 15 | 3 375 | 680 943 | 321 | 0.060 | 0.188 | 0.28 |
  | 20 | 8 000 | 1 594 323 | 428 | 0.198 | 0.462 | 0.29 |
  | 25 | 15 625 | 3 090 903 | 535 | 0.466 | 0.870 | 0.28 |
  | 30 | 27 000 | 5 314 683 | 641 | 0.974 | 1.519 | 0.29 |
  | 40 | 64 000 | 12 519 843 | 855 | 3.189 | 3.730 | 0.30 |
  | 50 | 125 000 | 24 361 803 | 1 069 | 8.036 | 7.518 | 0.31 |
  | 60 | 216 000 | 41 992 563 | 1 283 | 17.402 | 13.563 | 0.32 |

  From 15³ on, a step costs ~0.3 ns per dof (linear in the size); below,
  the GPU is not filled.
- **Grid limit (fixed 2026-12-02)**: launches were 1D grids, one cube per
  element, and wgpu/Metal allow 65 535 cubes per dimension: from 41³
  elements the launch failed in a CubeCL thread while the program went on
  (silently wrong timings). `GpuSpace` now folds the cubes into a 2D grid
  within `max_cube_count` (the kernels use the linear `CUBE_POS` /
  `ABSOLUTE_POS`); test `more_than_65535_elements`.
- `examples/bench.rs`: the layouts and the full step against the CPU.

## Tests

`tests/sweeps.rs`: hard-coded and table sweeps vs lobatto (`D`, `Dᵀ`; 4, 5,
7, 8 points); `ondomathx-sem`'s points are lobatto's. `tests/parity.rs`: both
physics, orders 3, 4, 6, 7: K·u of every layout vs `mlt_dg` (< 10⁻⁴), 60
leapfrog steps in the default layout vs the CPU (< 10⁻⁴), the default layouts;
and K·u on 41³ elements (more cubes than a grid dimension holds).
They need a GPU (Metal on the Mac).
