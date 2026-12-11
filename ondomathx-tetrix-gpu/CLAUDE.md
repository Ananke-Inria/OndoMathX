# ondomathx-tetrix-gpu

f32 GPU kernels (CubeCL 0.11.4) for `ondomathx-tetrix`: the element product
of the P2⁺ space (15-node tetrahedra, acoustics `∫ c ∇u·∇v`) and the
leapfrog update. Started 2026-12-02, after `ondomathx-sem-gpu`, with the same
principles. TetriX (CPU, f64) stays the reference and does all the setup.

## Decisions (2026-12-02)

- **Own workspace**, excluded from the root `Cargo.toml`, as sem-gpu.
  Backends by feature: `metal` (default), `wgpu`, `cuda`, `cpu`.
- **Scope**: TetriX's P2⁺ space as it is (straight tetrahedra, acoustics);
  the coefficient `c` may differ by element (`GpuP2Plus::new(space, coef,
  mass)`), folded into the element's matrix on the CPU.
- **One storage strategy, TetriX's**: one copy of each DoF per element, then
  the shared-DoF sum (fused with the update).
- **Geometry**: per element the 6 components of `c·J·G⁻¹G⁻ᵀ` (straight
  tetrahedra: one matrix per element, as TetriX's `sym_grad_def_origin`),
  computed in f64 from `grad_def` and uploaded once.
- **One thread per element** (15 nodes: values, matrix and temporaries fit in
  registers); a cube of 64 elements loads and stores its values together
  through shared memory (consecutive threads, consecutive addresses).
- **The element stiffness is generated** (`tools/gen_p2_plus_kernel.rs` →
  `src/p2_plus_kernel.rs`, `cargo run --bin gen_p2_plus_kernel`), constants
  from TetriX's public element functions, in two forms (`Variant`):
  - **dense** (`p2_plus_dense`): `K(A) = Σ_c a_c K_c`, the 6 constant 15×15
    matrices `K_c` probed from `tet_15::mlt_stiffness_opt` and written into
    the kernel's code (nothing stored per element but `A`); `K` symmetric,
    120 pairs formed in registers: ~945 multiply-adds per element;
  - **factorised** (`p2_plus_factorised`, the default): TetriX's chain
    (`tet_15 → tet_10b` change of basis, gradients at the 5 points of
    `tet_10_5`, `A` per point with the face terms, transposes, bubble block
    `Σ a_c KBB_c`, rank-one volume terms): ~500 multiply-adds. The constant
    linear steps are probed (`tet_15_10b`, `tet_10_5`; `KBB_c` through
    `tet_10b::mlt_stiffness_opt` on a bubble input, which returns exactly
    the bubble block) and emitted as sparse code; the steps in `A` follow
    `tet_10b::mlt_stiffness_opt`. Two constants local to that function are
    copied in the generator: `WEIGHT = 9/20`, `BUBBLE_MASS`.
- **Fused sum + update**: as sem-gpu's, but any number of copies (a vertex
  has up to 44 on the heart); the leapfrog in its increment form (below). **Common code with sem-gpu** (the update, the
  2D launch grid): to move to the toolbox later; duplicated for now.

## Results (M4 Pro, Metal via wgpu; CPU 10 threads; mains)

`examples/bench.rs`: the heart mesh refined 0, 1, 2 times (Kuhn, 8×).

| refinements | tetrahedra | DoFs | K·u CPU | K·u GPU dense | K·u GPU factorised | update CPU | update GPU | step CPU | step GPU |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 47 717 | 222 285 | 0.30 ms | 0.044 ms | 0.032 ms | 0.35 ms | 0.065 ms | 0.64 ms | 0.097 ms (6.6×) |
| 1 | 381 736 | 1 715 873 | 2.07 ms | 0.277 ms | 0.236 ms | 2.42 ms | 0.75 ms | 4.49 ms | 0.99 ms (4.5×) |
| 2 | 3 053 888 | 13 479 523 | 16.6 ms | 2.48 ms | 1.97 ms | 19.5 ms | 8.1 ms | 36.0 ms | 10.0 ms (3.6×) |

- The factorised form is 15–25 % faster than the dense one on K·u (and
  more accurate in f32: 5.7·10⁻⁶ vs 1.0·10⁻⁵ against TetriX).
- K·u scales linearly; **the update does not** (0.065 → 0.75 → 8.1 ms,
  ~75 GB/s at 2 refinements) and dominates on large meshes. Processing the
  DoFs in the order of their first copy changed nothing (tried, reverted).
  Not measured yet: the imbalance between vertex DoFs (20–44 copies) and the
  others (1–6) in a bundle of 32 threads.
- `examples/acoustic_wave_heart.rs` (TetriX's example on the GPU, binary
  `.vtk` snapshots): 8 491 steps in 0.73 s (0.09 ms/step), 29 snapshots;
  equal to TetriX's to 1.9·10⁻⁷–6.0·10⁻⁶ (increment form, below).

## f32 drift over long runs: the increment form (2026-12-02)

With the leapfrog update written as `uⁿ⁺¹ = 2uⁿ − uⁿ⁻¹ + Δⁿ` in f32, the heart
run's snapshots drifted from TetriX's f64 ones: 3.5·10⁻⁵ after 284 steps,
1.1·10⁻² after 8 491 (relative L2). Not a bug: the two element forms stayed
within 9.5·10⁻⁴ of each other, and the f64 scheme with only the update
emulated in f32 reproduced the drift almost exactly. Cause: `w = uⁿ − uⁿ⁻¹`
(≈ dt·∂u/∂t, ~10⁻² of `u` here) was only the difference of two rounded f32
states (relative error ε/(ω·dt) ≈ 100ε), and `Δ` (≈ 10⁻⁴ of `u`) was added
to numbers of the size of `u`.

**Decision**: the update uses the **increment form** (both GPU crates): the
state is `u` (per copy) and `w = uⁿ − uⁿ⁻¹` (per DoF), `wⁿ⁺¹ = wⁿ + Δⁿ`,
`uⁿ⁺¹ = uⁿ + wⁿ⁺¹`. The same iterates in exact arithmetic, the same cost.
Measured on the heart (GPU against TetriX f64, relative L2):

| snapshot (every 284 steps) | before | increment form |
|---|---|---|
| 0 | 3.5·10⁻⁵ | 1.9·10⁻⁷ |
| 4 | 3.7·10⁻⁴ | 3.8·10⁻⁷ |
| 9 | 5.6·10⁻³ | 2.5·10⁻⁶ |
| 19 | 8.2·10⁻³ | 3.9·10⁻⁶ |
| 28 | 1.1·10⁻² | 6.0·10⁻⁶ |

(60-step test: 3.7·10⁻⁶ → 1.3·10⁻⁷.) The remaining drift is f32 K·u
rounding (5.7·10⁻⁶ per product) growing slowly.

## Tests

`tests/parity.rs` (heart mesh): K·u in both forms against
`mlt_stiffness_dg` for `c = 1` and `c = 2.5` (< 10⁻⁴; 5.7·10⁻⁶ factorised,
1.0·10⁻⁵ dense), and 60 leapfrog steps against TetriX's scheme (< 10⁻⁴;
1.3·10⁻⁷ with the increment form). They need a GPU.
