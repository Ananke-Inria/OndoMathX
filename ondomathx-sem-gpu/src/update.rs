//! The shared-DoF sum fused with the leapfrog update, one thread per distinct
//! node `g` (on the GPU this beats two passes; on the CPU it does not, see
//! the `ondomathx-sem` design record):
//! ```text
//! s = Σ_copies (K_loc uⁿ),   uⁿ⁺¹ = 2uⁿ − uⁿ⁻¹ − a·m⁻¹·s + b·src,
//! ```
//! written to every copy (into `u_prev`), with `a = dt²`, `b = dt² g(tⁿ)`,
//! `m⁻¹` and `src = M⁻¹F` one value per distinct node (and component). For
//! `nc` components (1 acoustic, 3 elastic), `copies[p]` is the component-0
//! index `e·nc·nl + node` of copy `p`, the copies of `g` at
//! `offs[g]..offs[g+1]` (at most 8: hexahedra).

use cubecl::prelude::*;

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn sum_update(
    ku: &[f32],
    u_now: &[f32],
    u_prev: &mut [f32],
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
            let ic = i0 + c * nl;
            let v = 2.0f32 * u_now[ic] - u_prev[ic] - am * s + b * src[g * nc + c];
            for p in 0..m {
                u_prev[idx[p] + c * nl] = v;
            }
        }
    }
}
