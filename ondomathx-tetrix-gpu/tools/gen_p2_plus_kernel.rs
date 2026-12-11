//! Generates `src/p2_plus_kernel.rs`: the P2⁺ element stiffness of TetriX as
//! CubeCL functions (f32, constants inlined), in two forms.
//!
//! ```text
//! cargo run --bin gen_p2_plus_kernel > src/p2_plus_kernel.rs
//! ```
//!
//! TetriX's element product `y = K(A) u` (`tet_15::mlt_stiffness_opt`, 15
//! nodes) is linear in `u` and in the 6 components `a = (a₀₀, a₁₁, a₂₂, a₀₁,
//! a₀₂, a₁₂)` of the symmetric matrix `A = J·G⁻¹G⁻ᵀ`.
//!
//! - **dense** (`p2_plus_dense`): `K(A) = Σ_c a_c K_c` with the 6 constant
//!   15×15 matrices `K_c`, obtained by applying TetriX's function to the basis
//!   vectors; `K` is symmetric (checked), each pair `i ≤ j` is formed once.
//! - **factorised** (`p2_plus_factorised`): TetriX's own chain
//!   (`tet_15::mlt_stiffness_opt` → `tet_10b::mlt_stiffness_opt`): the change
//!   of basis `tet_15 → tet_10b`, the gradients at the 5 points of `tet_10_5`,
//!   `A` at each point with the face terms, the transposes, the bubble block
//!   `Σ_c a_c KBB_c` and the rank-one corrections. The constant linear steps
//!   are probed from TetriX's public functions (`tet_15_10b`, `tet_10_5`;
//!   `KBB_c` through `tet_10b::mlt_stiffness_opt` on a bubble input, which
//!   returns exactly the bubble block) and emitted as sparse code; the steps
//!   in `A` follow `tet_10b::mlt_stiffness_opt`.
#![allow(clippy::needless_range_loop)]

use nalgebra::Matrix3;
use ondomathx_tetrix::element::{tet_10_5, tet_10b, tet_15, tet_15_10b, tet_5};

const N: usize = 15;
/// The components of `a`, in the order of the kernels' argument.
const COMPONENTS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];
/// Local constants of `tet_10b::mlt_stiffness_opt` (not public there):
/// the face-bubble weight `WEIGHT` and `BUBBLE_MASS[j] = ∫_T φ_{10+j}`.
const WEIGHT: f64 = 9.0 / 20.0;
const BUBBLE_MASS: [f64; 5] = [3.0 / 80.0, 3.0 / 80.0, 3.0 / 80.0, 3.0 / 80.0, 16.0 / 315.0];

fn lit(v: f64) -> String {
    format!("{:.9e}f32", v as f32)
}

/// The symmetric basis matrix of component `c`.
fn basis(c: usize) -> Matrix3<f64> {
    let (r, s) = COMPONENTS[c];
    let mut a = Matrix3::zeros();
    a[(r, s)] = 1.0;
    a[(s, r)] = 1.0;
    a
}

/// The matrix `m[i][j]` of a linear map from `n_in` to `n_out` values.
fn probe(n_in: usize, n_out: usize, f: impl Fn(&[f64], &mut [f64])) -> Vec<Vec<f64>> {
    let mut m = vec![vec![0.0; n_in]; n_out];
    for j in 0..n_in {
        let mut e = vec![0.0; n_in];
        e[j] = 1.0;
        let mut col = vec![0.0; n_out];
        f(&e, &mut col);
        for i in 0..n_out {
            m[i][j] = col[i];
        }
    }
    m
}

/// `out[i] = Σ_j m[i][j]·inp(j)` as straight-line code, zeros skipped, ±1
/// written as additions.
fn emit(m: &[Vec<f64>], out: &str, inp: impl Fn(usize) -> String) -> String {
    let mut s = String::new();
    for (i, row) in m.iter().enumerate() {
        let mut t = String::new();
        for (j, &v) in row.iter().enumerate() {
            if v.abs() < 1e-14 {
                continue;
            }
            let x = inp(j);
            let term = if (v - 1.0).abs() < 1e-15 {
                format!(" + {x}")
            } else if (v + 1.0).abs() < 1e-15 {
                format!(" - {x}")
            } else if v < 0.0 {
                format!(" - {} * {x}", lit(-v))
            } else {
                format!(" + {} * {x}", lit(v))
            };
            t += &term;
        }
        let t = t.trim_start();
        let t = if t.is_empty() {
            "0.0f32".to_string()
        } else if let Some(r) = t.strip_prefix("+ ") {
            r.to_string()
        } else {
            format!("-{}", &t[2..])
        };
        s += &format!("    {out}[{i}] = {t};\n");
    }
    s
}

fn dense() {
    let k: Vec<Vec<Vec<f64>>> = (0..6)
        .map(|c| {
            probe(N, N, |e, o| {
                let mut out = [0.0; N];
                tet_15::mlt_stiffness_opt(e.try_into().unwrap(), &basis(c), &mut out);
                o.copy_from_slice(&out);
            })
        })
        .collect();
    let kmax = k.iter().flatten().flatten().fold(0.0f64, |m, v| m.max(v.abs()));
    for (c, kc) in k.iter().enumerate() {
        for i in 0..N {
            for j in 0..N {
                assert!((kc[i][j] - kc[j][i]).abs() <= 1e-12 * kmax, "K_{c} not symmetric at ({i}, {j})");
            }
        }
    }
    let zero = 1e-13 * kmax;
    println!("/// `y = K(A) u` on one element, dense form: `K(A) = Σ_c a_c K_c`.");
    println!("#[cube]");
    println!("pub fn p2_plus_dense(u: &Array<f32>, a: &Array<f32>, y: &mut Array<f32>) {{");
    for c in 0..6 {
        println!("    let a{c} = a[{c}];");
    }
    for i in 0..N {
        println!("    let u{i} = u[{i}];");
    }
    let mut terms_y: Vec<Vec<String>> = vec![vec![]; N];
    let mut fma = 0;
    for i in 0..N {
        for j in i..N {
            let t: Vec<String> = (0..6)
                .filter(|&c| k[c][i][j].abs() > zero)
                .map(|c| format!("{} * a{c}", lit(k[c][i][j])))
                .collect();
            if t.is_empty() {
                continue;
            }
            fma += t.len();
            println!("    let k{i}_{j} = {};", t.join(" + "));
            terms_y[i].push(format!("k{i}_{j} * u{j}"));
            if i != j {
                terms_y[j].push(format!("k{i}_{j} * u{i}"));
            }
        }
    }
    for (i, t) in terms_y.iter().enumerate() {
        fma += t.len();
        println!("    y[{i}] = {};", t.join(" + "));
    }
    println!("}}");
    eprintln!("dense: about {fma} multiply-adds per element");
}

fn factorised() {
    // Constant linear steps, probed from TetriX.
    let p = probe(N, N, |e, o| {
        let mut b = [0.0; N];
        tet_15_10b::tet_15_to_tet_10b(e.try_into().unwrap(), &mut b);
        o.copy_from_slice(&b);
    });
    let pt = probe(N, N, |e, o| {
        let mut a = [0.0; N];
        tet_15_10b::tet_15_to_tet_10b_transpose(e.try_into().unwrap(), &mut a);
        o.copy_from_slice(&a);
    });
    let g = probe(10, 15, tet_10_5::gradient_interpolation);
    let gt = probe(15, 10, tet_10_5::transpose_gradient_interpolation);
    // KBB_c: tet_10b's product on a pure bubble input gives the bubble block.
    let kbb: Vec<Vec<Vec<f64>>> = (0..6)
        .map(|c| {
            let full = probe(N, N, |e, o| {
                let mut out = [0.0; N];
                tet_10b::mlt_stiffness_opt(e.try_into().unwrap(), &basis(c), &mut out);
                o.copy_from_slice(&out);
            });
            (0..5).map(|r| (0..5).map(|q| full[10 + r][10 + q]).collect()).collect()
        })
        .collect();
    let w = tet_5::WEIGHTS; // W_FACE × 4, W_INTERIOR

    println!("/// `y = K(A) u` on one element, TetriX's factorised form (see the module doc).");
    println!("#[cube]");
    println!("pub fn p2_plus_factorised(u: &Array<f32>, a: &Array<f32>, y: &mut Array<f32>) {{");
    println!("    let a00 = a[0];\n    let a11 = a[1];\n    let a22 = a[2];\n    let a01 = a[3];\n    let a02 = a[4];\n    let a12 = a[5];");
    println!("    // 1. Change of basis tet_15 → tet_10b: b = P u.");
    println!("    let mut b = Array::<f32>::new(15usize);");
    print!("{}", emit(&p, "b", |j| format!("u[{j}]")));
    println!("    // 2. Bubble block: c[10 + r] = Σ_q (Σ_c a_c KBB_c[r][q]) b[10 + q].");
    println!("    let mut c = Array::<f32>::new(15usize);");
    let names = ["a00", "a11", "a22", "a01", "a02", "a12"];
    for r in 0..5 {
        let mut terms = vec![];
        for q in 0..5 {
            let t: Vec<String> = (0..6)
                .filter(|&cc| kbb[cc][r][q].abs() > 1e-14)
                .map(|cc| format!("{} * {}", lit(kbb[cc][r][q]), names[cc]))
                .collect();
            if !t.is_empty() {
                terms.push(format!("({}) * b[{}]", t.join(" + "), 10 + q));
            }
        }
        println!("    c[{}] = {};", 10 + r, terms.join(" + "));
    }
    println!("    // 3. Gradients of the P2 part at the 5 points (tet_10_5): g = G b[0..10].");
    println!("    let mut g = Array::<f32>::new(15usize);");
    print!("{}", emit(&g, "g", |j| format!("b[{j}]")));
    println!("    // 4. Faces k = 0..3: A·n_flux, the K_BP boundary term, then the folded");
    println!("    //    flux W_FACE·A·g_k + WEIGHT·b[10 + k]·(A·n_flux_k); interior point:");
    println!("    //    W_INTERIOR·A·g_4 (tet_10b::mlt_stiffness_opt).");
    println!("    let mut an = Array::<f32>::new(12usize);");
    println!("    an[0] = -0.5f32 * a02;\n    an[1] = -0.5f32 * a12;\n    an[2] = -0.5f32 * a22;");
    println!("    an[3] = -0.5f32 * a01;\n    an[4] = -0.5f32 * a11;\n    an[5] = -0.5f32 * a12;");
    println!("    an[6] = -0.5f32 * a00;\n    an[7] = -0.5f32 * a01;\n    an[8] = -0.5f32 * a02;");
    println!("    an[9] = 0.5f32 * (a00 + a01 + a02);\n    an[10] = 0.5f32 * (a01 + a11 + a12);\n    an[11] = 0.5f32 * (a02 + a12 + a22);");
    println!("    #[unroll]");
    println!("    for k in 0..4usize {{");
    println!("        let g0 = g[k * 3];\n        let g1 = g[k * 3 + 1];\n        let g2 = g[k * 3 + 2];");
    println!("        let b0 = an[k * 3];\n        let b1 = an[k * 3 + 1];\n        let b2 = an[k * 3 + 2];");
    println!("        c[10 + k] += {} * (b0 * g0 + b1 * g1 + b2 * g2);", lit(WEIGHT));
    println!("        let s = {} * b[10 + k];", lit(WEIGHT));
    println!("        g[k * 3] = {} * (a00 * g0 + a01 * g1 + a02 * g2) + s * b0;", lit(w[0]));
    println!("        g[k * 3 + 1] = {} * (a01 * g0 + a11 * g1 + a12 * g2) + s * b1;", lit(w[0]));
    println!("        g[k * 3 + 2] = {} * (a02 * g0 + a12 * g1 + a22 * g2) + s * b2;", lit(w[0]));
    println!("    }}");
    println!("    let h0 = g[12];\n    let h1 = g[13];\n    let h2 = g[14];");
    println!("    g[12] = {} * (a00 * h0 + a01 * h1 + a02 * h2);", lit(w[4]));
    println!("    g[13] = {} * (a01 * h0 + a11 * h1 + a12 * h2);", lit(w[4]));
    println!("    g[14] = {} * (a02 * h0 + a12 * h1 + a22 * h2);", lit(w[4]));
    println!("    // 5. P2 part: c[0..10] = Gᵀ g.");
    print!("{}", emit(&gt, "c", |j| format!("g[{j}]")));
    println!("    // 6. Volume terms: −div(A∇φ_i) ∫_T φ_j (div of a P2 function, constant).");
    println!("    let d01 = 2.0f32 * a01;\n    let d02 = 2.0f32 * a02;\n    let d12 = 2.0f32 * a12;");
    println!("    let mut dv = Array::<f32>::new(10usize);");
    println!("    dv[0] = 4.0f32 * (a00 + a11 + a22 + d01 + d02 + d12);");
    println!("    dv[1] = 4.0f32 * a00;\n    dv[2] = 4.0f32 * a11;\n    dv[3] = 4.0f32 * a22;");
    println!("    dv[4] = -4.0f32 * (2.0f32 * a00 + d01 + d02);\n    dv[5] = 4.0f32 * d01;");
    println!("    dv[6] = -4.0f32 * (2.0f32 * a11 + d01 + d12);\n    dv[7] = -4.0f32 * (2.0f32 * a22 + d02 + d12);");
    println!("    dv[8] = 4.0f32 * d02;\n    dv[9] = 4.0f32 * d12;");
    let bm: Vec<String> = (0..5).map(|j| format!("{} * b[{}]", lit(BUBBLE_MASS[j]), 10 + j)).collect();
    println!("    let bubble_dot = {};", bm.join(" + "));
    println!("    let mut div_dot = 0.0f32;");
    println!("    #[unroll]");
    println!("    for i in 0..10usize {{");
    println!("        div_dot += dv[i] * b[i];");
    println!("        c[i] -= dv[i] * bubble_dot;");
    println!("    }}");
    for j in 0..5 {
        println!("    c[{}] -= {} * div_dot;", 10 + j, lit(BUBBLE_MASS[j]));
    }
    println!("    // 7. Back to tet_15: y = Pᵀ c.");
    print!("{}", emit(&pt, "y", |j| format!("c[{j}]")));
    println!("}}");
    let nnz = |m: &[Vec<f64>]| m.iter().flatten().filter(|v| v.abs() > 1e-14).count();
    eprintln!(
        "factorised: P {} + Pᵀ {} + G {} + Gᵀ {} nonzeros, KBB {} coefficient terms",
        nnz(&p),
        nnz(&pt),
        nnz(&g),
        nnz(&gt),
        kbb.iter().flatten().flatten().filter(|v| v.abs() > 1e-14).count()
    );
}

fn main() {
    println!("//! The P2⁺ element stiffness of TetriX (15 nodes) for one element, f32, in");
    println!("//! two forms (dense and TetriX's factorised one).");
    println!("//! GENERATED by `tools/gen_p2_plus_kernel.rs`:");
    println!("//! `cargo run --bin gen_p2_plus_kernel > src/p2_plus_kernel.rs`; do not edit.");
    println!("//!");
    println!("//! `y = K(A) u`, `a = (a₀₀, a₁₁, a₂₂, a₀₁, a₀₂, a₁₂)` the symmetric matrix");
    println!("//! `A = J·G⁻¹G⁻ᵀ` of the element (times its coefficient). Constants from");
    println!("//! TetriX (`element::tet_15`, `tet_15_10b`, `tet_10_5`, `tet_10b`, `tet_5`),");
    println!("//! inlined as f32 literals. Checked against TetriX by `tests/parity.rs`.");
    println!();
    println!("#![allow(clippy::excessive_precision, clippy::approx_constant, clippy::too_many_lines)]");
    println!();
    println!("use cubecl::prelude::*;");
    println!();
    dense();
    println!();
    factorised();
}
