//! The acoustic element product `∫ (1/ρ) ∇p·∇q`, `y = K_loc u` on Q1
//! hexahedra, f32, in the two layouts of [`crate::layout`]. Storage
//! `[elem][node]` (1 component), `node = i + n·j + n²·k`, as `ondomathx-sem`
//! (`AcousticStiffness`).
//!
//! With `G[r] = ∂u/∂ξ_r` and the geometry of [`crate::geometry`]: the flux
//! `q = (1/ρ) ∇ₓu = (1/ρ) G·[g₁ g₂ g₃] / J`, tested through
//! `H[r] = w · sign(J) · q · g_r`, `y = Σ_r D_rᵀ H[r]`.
//!
//! Per element, `geo` holds the 21 coefficients and `coef` 1/ρ. Shared memory
//! per element: `4·n³ + 22` floats (a third of elasticity's), which is why the
//! per-line layout wins here (see [`crate::Variant`]).

use cubecl::prelude::*;

use crate::geometry::geometry;
use crate::layout::{line_index, line_op};

/// Values in the per-element shared block: 21 coefficients, 1/ρ.
const GEO: usize = 22;

/// At one point: `g` = reference gradient on entry, `H[r]` on exit.
#[cube]
fn point_flux(g: &mut Array<f32>, cg: &Array<f32>, w: f32, inv_rho: f32) {
    let s = inv_rho / cg[9];
    let mut q = Array::<f32>::new(3usize);
    #[unroll]
    for d in 0..3usize {
        q[d] = (g[0] * cg[d] + g[1] * cg[3 + d] + g[2] * cg[6 + d]) * s;
    }
    let mut ws = w;
    if cg[9] < 0.0f32 {
        ws = -w;
    }
    #[unroll]
    for r in 0..3usize {
        g[r] = ws * (q[0] * cg[r * 3] + q[1] * cg[r * 3 + 1] + q[2] * cg[r * 3 + 2]);
    }
}

/// Per-node layout: one cube per element, `n³` threads.
#[cube(launch_unchecked)]
pub fn ku_node(u: &[f32], y: &mut [f32], geo: &[f32], coef: &[f32], tab: &[f32], n_elem: u32, #[comptime] n: usize) {
    let nl = comptime![n * n * n];
    let nt = comptime![n * n + 2 * n];
    let mut s_u = Shared::<[f32]>::new_slice(comptime![n * n * n]);
    let mut s_h = Shared::<[f32]>::new_slice(comptime![3 * n * n * n]);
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
    if node == 21 {
        s_g[21] = coef[ee];
    }
    s_u[node] = u[ee * nl + node];
    sync_cube();

    let i = node % n;
    let j = (node / n) % n;
    let k = node / (n * n);
    let mut g = Array::<f32>::new(3usize);
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    #[unroll]
    for m in 0..n {
        a0 += s_t[i * n + m] * s_u[m + n * j + n * n * k];
        a1 += s_t[j * n + m] * s_u[i + n * m + n * n * k];
        a2 += s_t[k * n + m] * s_u[i + n * j + n * n * m];
    }
    g[0] = a0;
    g[1] = a1;
    g[2] = a2;
    let mut p = Array::<f32>::new(21usize);
    #[unroll]
    for q in 0..21usize {
        p[q] = s_g[q];
    }
    let pt = n * n + n;
    let mut cg = Array::<f32>::new(10usize);
    geometry(&p, s_t[pt + i], s_t[pt + j], s_t[pt + k], &mut cg);
    let w = s_t[n * n + i] * s_t[n * n + j] * s_t[n * n + k];
    point_flux(&mut g, &cg, w, s_g[21]);
    #[unroll]
    for r in 0..3usize {
        s_h[r * nl + node] = g[r];
    }
    sync_cube();

    let mut acc = 0.0f32;
    #[unroll]
    for m in 0..n {
        acc += s_t[m * n + i] * s_h[m + n * j + n * n * k];
        acc += s_t[m * n + j] * s_h[nl + i + n * m + n * n * k];
        acc += s_t[m * n + k] * s_h[2 * nl + i + n * j + n * n * m];
    }
    if valid {
        y[e * nl + node] = acc;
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
    let mut s_u = Shared::<[f32]>::new_slice(comptime![n * n * n]);
    let mut s_h = Shared::<[f32]>::new_slice(comptime![3 * n * n * n]);
    let mut s_t = Shared::<[f32]>::new_slice(comptime![n * n + 2 * n]);
    let mut s_g = Shared::<[f32]>::new_slice(GEO);
    let t = UNIT_POS_X as usize;
    let a = t % n;
    let b = t / n;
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
    if t == 0 {
        s_g[21] = coef[ee];
    }
    #[unroll]
    for r in 0..n {
        s_u[r * nn + t] = u[ee * nl + r * nn + t];
    }
    sync_cube();

    let mut lin = Array::<f32>::new(n);
    let mut out = Array::<f32>::new(n);
    #[unroll]
    for dir in 0..3usize {
        #[unroll]
        for m in 0..n {
            lin[m] = s_u[line_index(a, b, m, dir, n)];
        }
        line_op(&s_t, &lin, &mut out, n, false, hc);
        #[unroll]
        for m in 0..n {
            s_h[dir * nl + line_index(a, b, m, dir, n)] = out[m];
        }
    }
    sync_cube();

    let mut p = Array::<f32>::new(21usize);
    #[unroll]
    for q in 0..21usize {
        p[q] = s_g[q];
    }
    let pt = nn + n;
    let wab = s_t[nn + a] * s_t[nn + b];
    let mut g = Array::<f32>::new(3usize);
    let mut cg = Array::<f32>::new(10usize);
    #[unroll]
    for m in 0..n {
        let node = m + n * a + nn * b;
        #[unroll]
        for r in 0..3usize {
            g[r] = s_h[r * nl + node];
        }
        geometry(&p, s_t[pt + m], s_t[pt + a], s_t[pt + b], &mut cg);
        point_flux(&mut g, &cg, s_t[nn + m] * wab, s_g[21]);
        #[unroll]
        for r in 0..3usize {
            s_h[r * nl + node] = g[r];
        }
    }
    sync_cube();

    #[unroll]
    for dir in 0..3usize {
        #[unroll]
        for m in 0..n {
            lin[m] = s_h[dir * nl + line_index(a, b, m, dir, n)];
        }
        line_op(&s_t, &lin, &mut out, n, true, hc);
        #[unroll]
        for m in 0..n {
            let idx = line_index(a, b, m, dir, n);
            if comptime![dir == 0] {
                s_u[idx] = out[m];
            } else {
                s_u[idx] += out[m];
            }
        }
        sync_cube();
    }

    if valid {
        #[unroll]
        for r in 0..n {
            y[e * nl + r * nn + t] = s_u[r * nn + t];
        }
    }
}
