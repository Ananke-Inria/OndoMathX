//! GPU (f32) against TetriX (f64) on the heart mesh (47 717 P2⁺ tetrahedra):
//! the element product in both forms, then 60 steps of the heart example's
//! leapfrog scheme.

use ondomathx_mesh::mesh::UnstructuredMesh;
use ondomathx_tetrix::space::p2_plus::P2PlusSpace;
use ondomathx_tetrix_gpu::{GpuP2Plus, Variant};
use ondomathx_toolbox::field::Constant;
use ondomathx_toolbox::lal;
use ondomathx_toolbox::signals::{gaussian, ricker, ricker_delay};

fn rel(a: &[f64], b: &[f64]) -> f64 {
    let num: f64 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let den: f64 = b.iter().map(|y| y * y).sum();
    (num / den).sqrt()
}

fn heart() -> UnstructuredMesh {
    UnstructuredMesh::new_from_mesh(concat!(env!("CARGO_MANIFEST_DIR"), "/../ondomathx-mesh/assets/Heart.mesh")).unwrap()
}

#[test]
fn element_product_matches_tetrix() {
    let mesh = heart();
    let sp = P2PlusSpace::new(&mesh);
    let mut mass = vec![0.0; sp.num_dofs()];
    sp.assemble_mass(&Constant(1.0), &mut mass, 1.0);
    // A smooth continuous field.
    let mut u_cg = vec![0.0; sp.num_dofs()];
    for (i, v) in u_cg.iter_mut().enumerate() {
        let x = sp.dof_coordinate(i);
        *v = (0.05 * x[0]).sin() * (0.03 * x[1]).cos() + 0.01 * x[2];
    }
    let mut u = vec![0.0; sp.num_dg_dofs()];
    sp.scatter_cg(&u_cg, &mut u);
    for c in [1.0, 2.5] {
        let mut v = vec![0.0; u.len()];
        sp.mlt_stiffness_dg(&Constant(c), &u, &mut v, 1.0);
        let gpu = GpuP2Plus::new(&sp, |_| c, &mass);
        let (hu, hy) = (gpu.upload(&u), gpu.zeros());
        for variant in Variant::ALL {
            gpu.mlt_local_with(variant, &hu, &hy);
            let err = rel(&gpu.download(&hy), &v);
            eprintln!("coefficient {c}, {variant:?}: K·u relative error {err:.2e}");
            assert!(err < 1e-4, "coefficient {c}, {variant:?}: K·u relative error {err:.1e}");
        }
    }
}

#[test]
fn leapfrog_matches_tetrix() {
    let mesh = heart();
    let sp = P2PlusSpace::new(&mesh);
    let (n_dof, n_dg) = (sp.num_dofs(), sp.num_dg_dofs());
    let mut mass = vec![0.0; n_dof];
    sp.assemble_mass(&Constant(1.0), &mut mass, 1.0);
    // The heart example's source and time step.
    let src_cg: Vec<f64> = (0..n_dof)
        .map(|i| {
            let x = sp.dof_coordinate(i);
            gaussian(((x[0] - 20.0).powi(2) + (x[1] - 70.0).powi(2) + (x[2] - 70.0).powi(2)).sqrt(), 400.0)
        })
        .collect();
    let mut src_dg = vec![0.0; n_dg];
    sp.scatter_cg(&src_cg, &mut src_dg);
    let inner = |a: &[f64], b: &[f64]| {
        let (mut a_cg, mut b_cg) = (vec![0.0; n_dof], vec![0.0; n_dof]);
        sp.collect_avg_dg(a, &mut a_cg);
        sp.collect_avg_dg(b, &mut b_cg);
        a_cg.iter().zip(&b_cg).zip(&mass).map(|((x, y), m)| m * x * y).sum::<f64>()
    };
    let eig = lal::power_iteration(
        |v| sp.mlt_inverse_mass(v, &mass),
        |u, v| sp.mlt_stiffness_dg(&Constant(1.0), u, v, 1.0),
        inner,
        lal::start_vector(n_dg),
        1e-7,
        200,
    );
    let dt = 0.95 * 2.0 / eig.lambda.sqrt();
    let inv_cg: Vec<f64> = mass.iter().map(|m| 1.0 / m).collect();
    let mut inv_dg = vec![0.0; n_dg];
    sp.scatter_cg(&inv_cg, &mut inv_dg);
    let steps = 60;
    let (mut up, mut un, mut ku) = (vec![0.0; n_dg], vec![0.0; n_dg], vec![0.0; n_dg]);
    for step in 0..steps {
        let rk = ricker(step as f64 * dt, 0.20, ricker_delay(0.20));
        sp.mlt_stiffness_dg(&Constant(1.0), &un, &mut ku, 1.0);
        sp.sum_shared(&mut ku);
        lal::axpby_diag::<1>(15, 2.0, &un, -1.0, &mut up, -dt * dt, &inv_dg, &ku, Some((dt * dt * rk, &src_dg)));
        std::mem::swap(&mut up, &mut un);
    }
    let gpu = GpuP2Plus::new(&sp, |_| 1.0, &mass);
    let src = gpu.per_dof(&src_cg);
    for variant in Variant::ALL {
        let (hu, hw, hk) = (gpu.zeros(), gpu.zeros_per_dof(), gpu.zeros());
        for step in 0..steps {
            let rk = ricker(step as f64 * dt, 0.20, ricker_delay(0.20));
            gpu.mlt_local_with(variant, &hu, &hk);
            gpu.leapfrog_update(&hk, &hu, &hw, dt * dt, dt * dt * rk, &src);
        }
        let err = rel(&gpu.download(&hu), &un);
        eprintln!("{variant:?}: u after {steps} steps, relative difference {err:.2e}");
        assert!(err < 1e-4, "{variant:?}: u after {steps} steps, relative difference {err:.1e}");
    }
}
