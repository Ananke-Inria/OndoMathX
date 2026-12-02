//! The geometry of a Q1 hexahedron at a point, recomputed from the 21
//! coefficients of its trilinear map (nothing stored per point):
//! `x(ξ) = a + Σ_r b_r ξ_r + c₁ξ₂ξ₃ + c₂ξ₁ξ₃ + c₃ξ₁ξ₂ + d ξ₁ξ₂ξ₃` on `[0, 1]³`,
//! coefficients `b₁ b₂ b₃ c₁ c₂ c₃ d` (3 each) per element. The columns `f_r`
//! of the deformation gradient `F = ∂x/∂ξ`, then `g_r = f_{r+1} × f_{r+2}`
//! (the rows of `J F⁻¹`) and the Jacobian `J = det F = f₁ · g₁`.
//!
//! With `G` the reference gradient, `∇ₓu = G·[g₁ g₂ g₃] / J`; a flux `q` is
//! tested against the basis through `H_r = w · sign(J) · q · g_r`.

use cubecl::prelude::*;

/// `cg[r·3 + d] = g_r[d]` (rows of `J F⁻¹`), `cg[9] = J`, at the reference
/// point `(x1, x2, x3)`, from `p` (the 21 coefficients).
#[cube]
pub(crate) fn geometry(p: &Array<f32>, x1: f32, x2: f32, x3: f32, cg: &mut Array<f32>) {
    let x23 = x2 * x3;
    let x13 = x1 * x3;
    let x12 = x1 * x2;
    // Columns of F; b_r at 3(r−1), c₁ at 9, c₂ at 12, c₃ at 15, d at 18.
    let mut f = Array::<f32>::new(9usize);
    #[unroll]
    for a in 0..3usize {
        f[a] = p[a] + p[15 + a] * x2 + p[12 + a] * x3 + p[18 + a] * x23;
        f[3 + a] = p[3 + a] + p[15 + a] * x1 + p[9 + a] * x3 + p[18 + a] * x13;
        f[6 + a] = p[6 + a] + p[12 + a] * x1 + p[9 + a] * x2 + p[18 + a] * x12;
    }
    // g₁ = f₂ × f₃, g₂ = f₃ × f₁, g₃ = f₁ × f₂.
    #[unroll]
    for r in 0..3usize {
        let s = ((r + 1) % 3) * 3;
        let t = ((r + 2) % 3) * 3;
        cg[r * 3] = f[s + 1] * f[t + 2] - f[s + 2] * f[t + 1];
        cg[r * 3 + 1] = f[s + 2] * f[t] - f[s] * f[t + 2];
        cg[r * 3 + 2] = f[s] * f[t + 1] - f[s + 1] * f[t];
    }
    cg[9] = f[0] * cg[0] + f[1] * cg[1] + f[2] * cg[2];
}
