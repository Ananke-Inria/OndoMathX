//! GPU (f32) against the CPU reference (`ondomathx-sem`, f64) on general Q1
//! hexahedra, coefficients by label, both physics, orders 3, 4, 6, 7: the
//! element product in every layout, then a leapfrog run in the default one.

use ondomathx_sem::kernels::{AcousticStiffness, IsotropicElastic};
use ondomathx_sem::{GeoKind, Iso3, Numbering, PointKernel, Space};
use ondomathx_sem_gpu::{q1_test_cube, GpuSpace, Physics, Variant};
use ondomathx_toolbox::field::{Constant, PerLabel};
use ondomathx_toolbox::signals::{bump, ricker};
use ondomathx_toolbox::lal;

const LAMBDA: [(usize, f64); 3] = [(1, 2.0), (2, 4.0), (3, 1.5)];
const MU: [(usize, f64); 3] = [(1, 1.0), (2, 0.5), (3, 2.0)];
const RHO: [(usize, f64); 3] = [(1, 1.0), (2, 2.5), (3, 0.6)];

fn rel(a: &[f64], b: &[f64]) -> f64 {
    let num: f64 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let den: f64 = b.iter().map(|y| y * y).sum();
    (num / den).sqrt()
}

fn value(t: &[(usize, f64); 3], label: usize) -> f64 {
    t.iter().find(|p| p.0 == label).unwrap().1
}

/// K·u of every layout against `mlt_dg`, then `steps` leapfrog steps (default
/// layout, fused update) against the CPU run.
fn compare<const N: usize, const C: usize>(
    space: &Space<3, Iso3<N>>,
    k: &impl PointKernel<3, C>,
    gpu: &GpuSpace,
    u: &[f64],
    steps: usize,
) {
    let mut v = vec![0.0; u.len()];
    space.mlt_dg::<C>(k, u, &mut v, 1.0);
    let hu = gpu.upload(u);
    for variant in Variant::ALL.into_iter().filter(|&v| gpu.supports(v)) {
        let hy = gpu.zeros();
        gpu.mlt_local_with(variant, &hu, &hy);
        let err = rel(&gpu.download(&hy), &v);
        assert!(err < 1e-4, "{:?}, {N} points, {variant:?}: K·u relative error {err:.1e}", gpu.physics());
    }

    let density = Constant(1.0);
    let inv = space.inverse_mass(&density);
    let inv_diag = inv.diagonal().unwrap();
    let m_dg = space.mass_dg(&density); // the mass per node copy, for ⟨·, ·⟩_M
    let eig = lal::power_iteration(
        |y| inv.apply::<C>(y),                     // y ← M⁻¹ y
        |x, y| space.mlt_assembled::<C>(k, x, y),  // y ← K x
        |a, b| space.mass_inner::<C>(&m_dg, a, b), // ⟨a, b⟩_M
        space.start_vector::<C>(),
        1e-3,
        5000,
    );
    let dt = 0.95 * 2.0 / eig.lambda.sqrt();
    let mut source = space.load_dg::<C>(|x| {
        let mut s = [0.0; C];
        s[0] = bump(x, [0.5, 0.5, 0.5], 0.2, 1.0);
        s
    });
    space.sum_shared::<C>(&mut source);
    inv.apply::<C>(&mut source);
    let (mut up, mut un, mut kv) = (vec![0.0; u.len()], vec![0.0; u.len()], vec![0.0; u.len()]);
    for step in 0..steps {
        let g = ricker(step as f64 * dt, 7.0, 0.2);
        space.mlt_assembled::<C>(k, &un, &mut kv);
        space.axpby_diag::<C>(2.0, &un, -1.0, &mut up, -dt * dt, inv_diag, &kv, Some((dt * dt * g, &source)));
        std::mem::swap(&mut up, &mut un);
    }
    let src = gpu.per_node(&source);
    let (hu, hw, hk) = (gpu.zeros(), gpu.zeros_per_node(), gpu.zeros());
    for step in 0..steps {
        let g = ricker(step as f64 * dt, 7.0, 0.2);
        gpu.mlt_local(&hu, &hk);
        gpu.leapfrog_update(&hk, &hu, &hw, dt * dt, dt * dt * g, &src);
    }
    let err = rel(&gpu.download(&hu), &un);
    assert!(err < 1e-4, "{:?}, {N} points: u after {steps} steps, relative difference {err:.1e}", gpu.physics());
}

fn check<const N: usize>(nc: usize, steps: usize) {
    let mesh = q1_test_cube(nc);
    let space = Space::<3, Iso3<N>>::new(&mesh, Numbering::Continuous);
    assert_eq!(space.elements(GeoKind::Q1).len(), space.num_elements(), "all elements general Q1");
    let inv = space.inverse_mass(&Constant(1.0));
    let inv_diag = inv.diagonal().unwrap();

    let k = IsotropicElastic { lambda: PerLabel::from_pairs(&LAMBDA), mu: PerLabel::from_pairs(&MU) };
    let lame = |e: usize| (value(&LAMBDA, space.get_label(e)), value(&MU, space.get_label(e)));
    let gpu = GpuSpace::elastic(&space, lame, inv_diag);
    assert_eq!(gpu.default_variant(), Variant::NodeTable);
    let u = space.sample::<3>(|x| [(x[0] + 0.3).sin() * x[1], (2.0 * x[1]).cos() + x[2] * x[0], x[2] * x[2] - x[0]]);
    compare(&space, &k, &gpu, &u, steps);

    let k = AcousticStiffness { rho: PerLabel::from_pairs(&RHO) };
    let gpu = GpuSpace::acoustic(&space, |e| value(&RHO, space.get_label(e)), inv_diag);
    assert_eq!(gpu.physics(), Physics::Acoustic);
    let expected = if N <= 4 { Variant::NodeTable } else { Variant::LineHardCoded };
    assert_eq!(gpu.default_variant(), expected);
    let u = space.sample::<1>(|x| [(x[0] + 0.3).sin() * x[1] + (2.0 * x[1]).cos() * x[2]]);
    compare(&space, &k, &gpu, &u, steps);
}

/// 4 points: the line layout has 16 threads, fewer than the 21 coefficients.
#[test]
fn order_3_matches_the_cpu() {
    check::<4>(4, 60);
}

#[test]
fn order_4_matches_the_cpu() {
    check::<5>(4, 60);
}

#[test]
fn order_6_matches_the_cpu() {
    check::<7>(3, 60);
}

#[test]
fn order_7_matches_the_cpu() {
    check::<8>(3, 60);
}

/// More elements than cubes per grid dimension (65 535 on Metal/wgpu): the
/// launches fold the cubes into a 2D grid. 41³ = 68 921 elements, order 3.
#[test]
fn more_than_65535_elements() {
    let mesh = q1_test_cube(41);
    let space = Space::<3, Iso3<4>>::new(&mesh, Numbering::Continuous);
    assert!(space.num_elements() > 65_535);
    let k = IsotropicElastic { lambda: Constant(2.0), mu: Constant(1.0) };
    let inv = space.inverse_mass(&Constant(1.0));
    let gpu = GpuSpace::elastic(&space, |_| (2.0, 1.0), inv.diagonal().unwrap());
    let u = space.sample::<3>(|x| [x[1] * x[2], (x[0] + x[2]).sin(), x[0] * x[1]]);
    let mut v = vec![0.0; u.len()];
    space.mlt_dg::<3>(&k, &u, &mut v, 1.0);
    let (hu, hy) = (gpu.upload(&u), gpu.zeros());
    gpu.mlt_local(&hu, &hy);
    let err = rel(&gpu.download(&hy), &v);
    assert!(err < 1e-4, "K·u relative error {err:.1e}");
}
