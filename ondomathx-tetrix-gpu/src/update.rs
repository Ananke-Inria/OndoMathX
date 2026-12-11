//! The shared-DoF sum fused with the leapfrog update, one thread per DoF `g`
//! (the counterpart of `ondomathx-sem-gpu`'s; common code, to move to the
//! toolbox).
//!
//! The leapfrog scheme `uⁿ⁺¹ = 2uⁿ − uⁿ⁻¹ + Δⁿ` in its **increment form**,
//! with `w = uⁿ − uⁿ⁻¹` (one value per DoF):
//! ```text
//! s = Σ_copies (K_loc uⁿ),   Δⁿ = −a·m⁻¹·s + b·src,
//! wⁿ⁺¹ = wⁿ + Δⁿ,            uⁿ⁺¹ = uⁿ + wⁿ⁺¹   (written to every copy),
//! ```
//! `a = dt²`, `b = dt² g(tⁿ)`, `m⁻¹` and `src` one value per DoF. The same
//! iterates as `2uⁿ − uⁿ⁻¹ + Δⁿ` in exact arithmetic; in f32, `w`
//! (≈ dt·∂u/∂t, small next to `u`) keeps its own precision instead of being
//! the difference of two rounded states: on the heart (8 491 steps) the
//! drift from f64 drops from 1.1·10⁻² (see the design record). The copies of
//! `g` are `copies[offs[g]..offs[g+1]]` (stored indices): any number (a
//! vertex of a tetrahedral mesh can have 40 and more), read twice.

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
    n_dof: u32,
) {
    let g = ABSOLUTE_POS;
    if g < n_dof as usize {
        let start = offs[g] as usize;
        let end = offs[g + 1] as usize;
        let mut s = 0.0f32;
        for p in start..end {
            s += ku[copies[p] as usize];
        }
        let wg = w[g] - a * inv_mass[g] * s + b * src[g];
        w[g] = wg;
        let v = u[copies[start] as usize] + wg;
        for p in start..end {
            u[copies[p] as usize] = v;
        }
    }
}
