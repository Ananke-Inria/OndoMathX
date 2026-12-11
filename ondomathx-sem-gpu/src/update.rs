//! The shared-DoF sum fused with the leapfrog update, one thread per distinct
//! node `g` (on the GPU this beats two passes; on the CPU it does not, see
//! the `ondomathx-sem` design record). Common code with
//! `ondomathx-tetrix-gpu`, to move to the toolbox.
//!
//! The leapfrog scheme `uⁿ⁺¹ = 2uⁿ − uⁿ⁻¹ + Δⁿ` in its **increment form**,
//! with `w = uⁿ − uⁿ⁻¹` (one value per distinct node and component):
//! ```text
//! s = Σ_copies (K_loc uⁿ),   Δⁿ = −a·m⁻¹·s + b·src,
//! wⁿ⁺¹ = wⁿ + Δⁿ,            uⁿ⁺¹ = uⁿ + wⁿ⁺¹   (written to every copy),
//! ```
//! `a = dt²`, `b = dt² g(tⁿ)`, `m⁻¹` and `src = M⁻¹F` one value per distinct
//! node (and component). The same iterates as `2uⁿ − uⁿ⁻¹ + Δⁿ` in exact
//! arithmetic; in f32, `w` (≈ dt·∂u/∂t, small next to `u`) keeps its own
//! precision instead of being the difference of two rounded states, and `Δ`
//! (≈ dt²·∂²u/∂t²) is added to a number of its size: on TetriX's heart
//! (8 491 steps) the drift from f64 drops from 1.1·10⁻² to ~10⁻⁶ (see the
//! design record).
//!
//! For `nc` components (1 acoustic, 3 elastic), `copies[p]` is the
//! component-0 index `e·nc·nl + node` of copy `p`, the copies of `g` at
//! `offs[g]..offs[g+1]` (at most 8: hexahedra).

use cubecl::prelude::*;

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn sum_update(
    ku: &[f32],
    u: &mut [f32],
    w: &mut [f32],
    inv_mass: &[f32],
    src: &[f32],
    offs: &[u32],
    copies: &[u32],
    a: f32,
    b: f32,
    n_unique: u32,
    #[comptime] nl: usize,
    #[comptime] nc: usize,
) {
    let g = ABSOLUTE_POS;
    if g < n_unique as usize {
        let start = offs[g] as usize;
        let m = offs[g + 1] as usize - start;
        // The copies' indices, read once.
        let mut idx = Array::<usize>::new(8usize);
        for p in 0..m {
            idx[p] = copies[start + p] as usize;
        }
        let i0 = idx[0];
        let am = a * inv_mass[g];
        #[unroll]
        for c in 0..nc {
            let mut s = 0.0f32;
            for p in 0..m {
                s += ku[idx[p] + c * nl];
            }
            let wg = w[g * nc + c] - am * s + b * src[g * nc + c];
            w[g * nc + c] = wg;
            let v = u[i0 + c * nl] + wg;
            for p in 0..m {
                u[idx[p] + c * nl] = v;
            }
        }
    }
}
