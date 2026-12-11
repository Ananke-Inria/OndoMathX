//! The element product `y = K_loc u` of the P2⁺ space (acoustics,
//! `∫ c ∇u·∇v`), one thread per element. Storage `[elem][node]`, 15 nodes,
//! as TetriX. Per element, `amat` holds the 6 components of
//! `c·J·G⁻¹G⁻ᵀ` (straight tetrahedra: one matrix per element).
//!
//! A cube of `w` elements loads its `15·w` values together (consecutive
//! threads, consecutive addresses) into shared memory, each thread computes
//! its element in registers ([`crate::p2_plus_kernel`], dense or TetriX's
//! factorised form), and the results go back the same way.

use cubecl::prelude::*;

use crate::p2_plus_kernel::{p2_plus_dense, p2_plus_factorised};

const NLOC: usize = 15;

#[cube(launch_unchecked)]
pub fn ku_element(
    u: &[f32],
    y: &mut [f32],
    amat: &[f32],
    n_elem: u32,
    #[comptime] w: usize,
    #[comptime] factorised: bool,
) {
    let mut s = Shared::<[f32]>::new_slice(comptime![w * NLOC]);
    let t = UNIT_POS as usize;
    let e0 = CUBE_POS * w;
    let n_values = n_elem as usize * NLOC;
    // Coalesced load: value r·w + t of the cube's block.
    #[unroll]
    for r in 0..NLOC {
        let idx = r * w + t;
        let gi = e0 * NLOC + idx;
        let mut v = 0.0f32;
        if gi < n_values {
            v = u[gi];
        }
        s[idx] = v;
    }
    sync_cube();

    let e = e0 + t;
    let mut ee = e;
    if e >= n_elem as usize {
        ee = 0;
    }
    let mut ul = Array::<f32>::new(NLOC);
    #[unroll]
    for i in 0..NLOC {
        ul[i] = s[t * NLOC + i];
    }
    let mut al = Array::<f32>::new(6usize);
    #[unroll]
    for c in 0..6usize {
        al[c] = amat[ee * 6 + c];
    }
    let mut yl = Array::<f32>::new(NLOC);
    if comptime![factorised] {
        p2_plus_factorised(&ul, &al, &mut yl);
    } else {
        p2_plus_dense(&ul, &al, &mut yl);
    }
    sync_cube();
    #[unroll]
    for i in 0..NLOC {
        s[t * NLOC + i] = yl[i];
    }
    sync_cube();

    #[unroll]
    for r in 0..NLOC {
        let idx = r * w + t;
        let gi = e0 * NLOC + idx;
        if gi < n_values {
            y[gi] = s[idx];
        }
    }
}
