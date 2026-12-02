//! The element product of isotropic elasticity, `∫ σ(u) : ε(v)`,
//! `σ = λ tr(ε) I + 2μ ε`, `y = K_loc u` on Q1 hexahedra, f32, in the two
//! layouts of [`crate::layout`]. Storage `[elem][comp][node]` (3 components),
//! `node = i + n·j + n²·k`, as `ondomathx-sem`.
//!
//! With `G[c][r] = ∂u_c/∂ξ_r` and the geometry of [`crate::geometry`]:
//! `∇ₓu = G·[g₁ g₂ g₃] / J`, and the flux tested against the basis is
//! `H[c][r] = w · sign(J) · Σ_d σ[c][d] g_r[d]`, `y_c = Σ_r D_rᵀ H[c][r]`.
//!
//! Per element, `geo` holds the 21 coefficients and `coef` (λ, μ); `tab` is
//! `D` (`n²`), the weights (`n`) and the points (`n`) on `[0, 1]`. Shared
//! memory per element: `12·n³ + 23` floats.

use cubecl::prelude::*;

use crate::geometry::geometry;
use crate::layout::{line_index, line_op};

/// Values in the per-element shared block: 21 coefficients, λ, μ.
const GEO: usize = 23;

/// At one point: `gh` holds `G[c][r]` at `c·3 + r` on entry and `H[c][r]` on
/// exit. `w` is the tensor GLL weight of the point.
#[cube]
fn point_flux(gh: &mut Array<f32>, cg: &Array<f32>, w: f32, lam: f32, mu: f32) {
    let inv_j = 1.0f32 / cg[9];
    let mut gx = Array::<f32>::new(9usize);
    #[unroll]
    for c in 0..3usize {
        #[unroll]
        for d in 0..3usize {
            gx[c * 3 + d] = (gh[c * 3] * cg[d] + gh[c * 3 + 1] * cg[3 + d] + gh[c * 3 + 2] * cg[6 + d]) * inv_j;
        }
    }
    let ltr = lam * (gx[0] + gx[4] + gx[8]);
    let mut sg = Array::<f32>::new(9usize);
    #[unroll]
    for c in 0..3usize {
        #[unroll]
        for d in 0..3usize {
            sg[c * 3 + d] = mu * (gx[c * 3 + d] + gx[d * 3 + c]);
        }
    }
    sg[0] += ltr;
    sg[4] += ltr;
    sg[8] += ltr;
    let mut ws = w;
    if cg[9] < 0.0f32 {
        ws = -w;
    }
    #[unroll]
    for c in 0..3usize {
        #[unroll]
        for r in 0..3usize {
            gh[c * 3 + r] = ws * (sg[c * 3] * cg[r * 3] + sg[c * 3 + 1] * cg[r * 3 + 1] + sg[c * 3 + 2] * cg[r * 3 + 2]);
        }
    }
}

/// Per-node layout: one cube per element, `n³` threads.
#[cube(launch_unchecked)]
pub fn ku_node(u: &[f32], y: &mut [f32], geo: &[f32], coef: &[f32], tab: &[f32], n_elem: u32, #[comptime] n: usize) {
    let nl = comptime![n * n * n];
    let nt = comptime![n * n + 2 * n];
    let mut s_u = Shared::<[f32]>::new_slice(comptime![3 * n * n * n]);
    let mut s_h = Shared::<[f32]>::new_slice(comptime![9 * n * n * n]);
    let mut s_t = Shared::<[f32]>::new_slice(comptime![n * n + 2 * n]);
    let mut s_g = Shared::<[f32]>::new_slice(GEO);
    let node = UNIT_POS_X as usize;
    if node < nt {
        s_t[node] = tab[node];
    }
    let e = CUBE_POS;
    let valid = e < n_elem as usize;
    let mut ee = e;
    if !valid {
        ee = 0;
    }
    if node < 21 {
        s_g[node] = geo[ee * 21 + node];
    }
    if node < 2 {
        s_g[21 + node] = coef[ee * 2 + node];
    }
    #[unroll]
    for c in 0..3usize {
        s_u[c * nl + node] = u[ee * 3 * nl + c * nl + node];
    }
    sync_cube();

    let i = node % n;
    let j = (node / n) % n;
    let k = node / (n * n);
    let mut gh = Array::<f32>::new(9usize);
    #[unroll]
    for c in 0..3usize {
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        #[unroll]
        for m in 0..n {
            a0 += s_t[i * n + m] * s_u[c * nl + m + n * j + n * n * k];
            a1 += s_t[j * n + m] * s_u[c * nl + i + n * m + n * n * k];
            a2 += s_t[k * n + m] * s_u[c * nl + i + n * j + n * n * m];
        }
        gh[c * 3] = a0;
        gh[c * 3 + 1] = a1;
        gh[c * 3 + 2] = a2;
    }
    let mut p = Array::<f32>::new(21usize);
    #[unroll]
    for q in 0..21usize {
        p[q] = s_g[q];
    }
    let pt = n * n + n;
    let mut cg = Array::<f32>::new(10usize);
    geometry(&p, s_t[pt + i], s_t[pt + j], s_t[pt + k], &mut cg);
    let w = s_t[n * n + i] * s_t[n * n + j] * s_t[n * n + k];
    point_flux(&mut gh, &cg, w, s_g[21], s_g[22]);
    #[unroll]
    for q in 0..9usize {
        s_h[q * nl + node] = gh[q];
    }
    sync_cube();

    #[unroll]
    for c in 0..3usize {
        let mut acc = 0.0f32;
        #[unroll]
        for m in 0..n {
            acc += s_t[m * n + i] * s_h[(c * 3) * nl + m + n * j + n * n * k];
            acc += s_t[m * n + j] * s_h[(c * 3 + 1) * nl + i + n * m + n * n * k];
            acc += s_t[m * n + k] * s_h[(c * 3 + 2) * nl + i + n * j + n * n * m];
        }
        if valid {
            y[e * 3 * nl + c * nl + node] = acc;
        }
    }
}

/// Per-line layout: one cube per element, `n²` threads; `hc`: hard-coded
/// sweeps (4, 5, 7 or 8 points) instead of the table.
#[cube(launch_unchecked)]
pub fn ku_line(
    u: &[f32],
    y: &mut [f32],
    geo: &[f32],
    coef: &[f32],
    tab: &[f32],
    n_elem: u32,
    #[comptime] n: usize,
    #[comptime] hc: bool,
) {
    let nl = comptime![n * n * n];
    let nn = comptime![n * n];
    let nt = comptime![n * n + 2 * n];
    let mut s_u = Shared::<[f32]>::new_slice(comptime![3 * n * n * n]);
    let mut s_h = Shared::<[f32]>::new_slice(comptime![9 * n * n * n]);
    let mut s_t = Shared::<[f32]>::new_slice(comptime![n * n + 2 * n]);
    let mut s_g = Shared::<[f32]>::new_slice(GEO);
    let t = UNIT_POS_X as usize;
    let a = t % n;
    let b = t / n;
    // Tables and the 21 coefficients with n² threads (16 for n = 4): in steps.
    let mut q = t;
    while q < nt {
        s_t[q] = tab[q];
        q += nn;
    }
    let e = CUBE_POS;
    let valid = e < n_elem as usize;
    let mut ee = e;
    if !valid {
        ee = 0;
    }
    let mut q2 = t;
    while q2 < 21 {
        s_g[q2] = geo[ee * 21 + q2];
        q2 += nn;
    }
    if t < 2 {
        s_g[21 + t] = coef[ee * 2 + t];
    }
    // Coalesced load of the 3·n³ values of u, n² at a time.
    #[unroll]
    for r in 0..comptime![3 * n] {
        s_u[r * nn + t] = u[ee * 3 * nl + r * nn + t];
    }
    sync_cube();

    // Reference gradients: G[c][dir] along the lines of direction dir.
    let mut lin = Array::<f32>::new(n);
    let mut out = Array::<f32>::new(n);
    #[unroll]
    for c in 0..3usize {
        #[unroll]
        for dir in 0..3usize {
            #[unroll]
            for m in 0..n {
                lin[m] = s_u[c * nl + line_index(a, b, m, dir, n)];
            }
            line_op(&s_t, &lin, &mut out, n, false, hc);
            #[unroll]
            for m in 0..n {
                s_h[(c * 3 + dir) * nl + line_index(a, b, m, dir, n)] = out[m];
            }
        }
    }
    sync_cube();

    // Point loop: this thread's x-line, points (m, a, b).
    let mut p = Array::<f32>::new(21usize);
    #[unroll]
    for q in 0..21usize {
        p[q] = s_g[q];
    }
    let pt = nn + n;
    let wab = s_t[nn + a] * s_t[nn + b];
    let mut gh = Array::<f32>::new(9usize);
    let mut cg = Array::<f32>::new(10usize);
    #[unroll]
    for m in 0..n {
        let node = m + n * a + nn * b;
        #[unroll]
        for q in 0..9usize {
            gh[q] = s_h[q * nl + node];
        }
        geometry(&p, s_t[pt + m], s_t[pt + a], s_t[pt + b], &mut cg);
        point_flux(&mut gh, &cg, s_t[nn + m] * wab, s_g[21], s_g[22]);
        #[unroll]
        for q in 0..9usize {
            s_h[q * nl + node] = gh[q];
        }
    }
    sync_cube();

    // y_c = Σ_dir D_dirᵀ H[c][dir], one direction at a time, accumulated in s_u.
    #[unroll]
    for dir in 0..3usize {
        #[unroll]
        for c in 0..3usize {
            #[unroll]
            for m in 0..n {
                lin[m] = s_h[(c * 3 + dir) * nl + line_index(a, b, m, dir, n)];
            }
            line_op(&s_t, &lin, &mut out, n, true, hc);
            #[unroll]
            for m in 0..n {
                let idx = c * nl + line_index(a, b, m, dir, n);
                if comptime![dir == 0] {
                    s_u[idx] = out[m];
                } else {
                    s_u[idx] += out[m];
                }
            }
        }
        sync_cube();
    }

    if valid {
        #[unroll]
        for r in 0..comptime![3 * n] {
            y[e * 3 * nl + r * nn + t] = s_u[r * nn + t];
        }
    }
}
