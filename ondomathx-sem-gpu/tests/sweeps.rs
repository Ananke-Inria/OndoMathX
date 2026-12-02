//! The 1D sweeps on the GPU against lobatto's f64 matrix: the hard-coded ones
//! (`sweep_hc`, generated) and the table ones, `D` and `Dᵀ`, 4, 5, 7 and 8
//! points.

use cubecl::prelude::*;
use cubecl::Device;
use lobatto::quadrature::gauss_lobatto_on_unit_interval;
use lobatto::tables::derivative_matrix_dyn;
use ondomathx_sem::{Iso3, Numbering, Space};
use ondomathx_sem_gpu::sweep_hc::line_hc;
use ondomathx_sem_gpu::sweep_table::line_table;

/// Thread `j` applies the operator to the unit vector `e_j`: `out[j·n + i]` is
/// `M[i][j]`.
#[cube(launch)]
fn columns(tab: &[f32], out: &mut [f32], #[comptime] n: usize, #[comptime] transpose: bool, #[comptime] hc: bool) {
    let j = UNIT_POS as usize;
    let mut lin = Array::<f32>::new(n);
    let mut res = Array::<f32>::new(n);
    #[unroll]
    for m in 0..n {
        lin[m] = 0.0f32;
    }
    lin[j] = 1.0f32;
    if comptime![hc] {
        line_hc(&lin, &mut res, n, transpose);
    } else {
        line_table(tab, &lin, &mut res, n, transpose);
    }
    #[unroll]
    for i in 0..n {
        out[j * n + i] = res[i];
    }
}

#[test]
fn sweeps_match_lobatto() {
    let client = Device::default().client();
    for n in [4usize, 5, 7, 8] {
        let (x, _) = gauss_lobatto_on_unit_interval(n);
        let d = derivative_matrix_dyn(&x, &x);
        let tab: Vec<f32> = d.iter().flatten().map(|&v| v as f32).collect();
        let htab = client.create_from_slice(f32::as_bytes(&tab));
        let dmax = d.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs()));
        for transpose in [false, true] {
            for hc in [false, true] {
                let out = client.empty(n * n * 4);
                columns::launch(
                    &client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(n as u32),
                    unsafe { BufferArg::from_raw_parts(htab.clone(), n * n) },
                    unsafe { BufferArg::from_raw_parts(out.clone(), n * n) },
                    n,
                    transpose,
                    hc,
                );
                let got = f32::from_bytes(&client.read_one(out).unwrap()).to_vec();
                for j in 0..n {
                    for i in 0..n {
                        let want = if transpose { d[j][i] } else { d[i][j] };
                        let err = (got[j * n + i] as f64 - want).abs();
                        assert!(
                            err <= 2e-6 * dmax,
                            "n {n}, transpose {transpose}, hard-coded {hc}: M[{i}][{j}] = {} vs {want}",
                            got[j * n + i]
                        );
                    }
                }
            }
        }
    }
}

/// The GPU tables assume `ondomathx-sem`'s points are lobatto's GLL points on
/// `[0, 1]`.
#[test]
fn sem_points_are_lobatto_points() {
    let mesh = ondomathx_sem_gpu::q1_test_cube(1);
    let s5 = Space::<3, Iso3<5>>::new(&mesh, Numbering::Continuous);
    let s7 = Space::<3, Iso3<7>>::new(&mesh, Numbering::Continuous);
    for (pts, n) in [(s5.points_1d(0).to_vec(), 5), (s7.points_1d(0).to_vec(), 7)] {
        let (x, _) = gauss_lobatto_on_unit_interval(n);
        for (a, b) in pts.iter().zip(&x) {
            assert!((a - b).abs() <= 1e-15, "{a} vs {b}");
        }
    }
}
