//! GPU (f32) against TetriX (f64, 10 threads) on the heart mesh, refined 0,
//! 1, 2 times (8× elements each): the element product in both forms, the
//! update, and a full leapfrog step.
//!
//! ```text
//! cargo run --release --example bench [-- refinements…]   (default 0 1 2)
//! ```
use std::time::Instant;

use ondomathx_mesh::mesh::UnstructuredMesh;
use ondomathx_tetrix::space::p2_plus::P2PlusSpace;
use ondomathx_tetrix_gpu::{GpuP2Plus, Variant};
use ondomathx_toolbox::field::Constant;
use ondomathx_toolbox::lal;

fn best(reps: usize, mut f: impl FnMut()) -> f64 {
    f();
    let mut b = f64::INFINITY;
    for _ in 0..5 {
        let t = Instant::now();
        for _ in 0..reps {
            f();
        }
        b = b.min(t.elapsed().as_secs_f64() / reps as f64);
    }
    b
}

fn main() {
    rayon::ThreadPoolBuilder::new().num_threads(10).build_global().unwrap();
    let levels: Vec<usize> = {
        let a: Vec<usize> = std::env::args().skip(1).map(|s| s.parse().unwrap()).collect();
        if a.is_empty() { vec![0, 1, 2] } else { a }
    };
    let mut mesh = UnstructuredMesh::new_from_mesh(concat!(env!("CARGO_MANIFEST_DIR"), "/../ondomathx-mesh/assets/Heart.mesh")).unwrap();
    let mut level = 0;
    println!("| refinements | tetrahedra | DoFs | K·u CPU | K·u GPU dense | K·u GPU factorised | update CPU | update GPU | step CPU | step GPU |");
    println!("|---|---|---|---|---|---|---|---|---|---|");
    for &target in &levels {
        while level < target {
            mesh = mesh.uniform_refine().0;
            level += 1;
        }
        let sp = P2PlusSpace::new(&mesh);
        let (n_dof, n_dg) = (sp.num_dofs(), sp.num_dg_dofs());
        let mut mass = vec![0.0; n_dof];
        sp.assemble_mass(&Constant(1.0), &mut mass, 1.0);
        let inv_cg: Vec<f64> = mass.iter().map(|m| 1.0 / m).collect();
        let mut inv_dg = vec![0.0; n_dg];
        sp.scatter_cg(&inv_cg, &mut inv_dg);
        let u: Vec<f64> = (0..n_dg).map(|i| ((i * 7919) % 1000) as f64 * 1e-3).collect();
        let (mut v, mut w) = (vec![0.0; n_dg], u.clone());
        // CPU, f64.
        let k_cpu = best(10, || sp.mlt_stiffness_dg(&Constant(1.0), &u, &mut v, 1.0));
        let up_cpu = best(10, || {
            sp.sum_shared(&mut v);
            lal::axpby_diag::<1>(15, 2.0, &u, -1.0, &mut w, -1e-9, &inv_dg, &v, Some((1e-9, &u)));
        });
        // GPU, f32: 50 launches queued, then one wait.
        let gpu = GpuP2Plus::new(&sp, |_| 1.0, &mass);
        let (hu, hk, hw) = (gpu.upload(&u), gpu.zeros(), gpu.zeros_per_dof());
        let src = gpu.per_dof(&vec![0.0; n_dof]);
        let t_gpu = |f: &dyn Fn()| {
            best(1, || {
                for _ in 0..50 {
                    f();
                }
                gpu.sync();
            }) / 50.0
        };
        let k_dense = t_gpu(&|| gpu.mlt_local_with(Variant::Dense, &hu, &hk));
        let k_fact = t_gpu(&|| gpu.mlt_local_with(Variant::Factorised, &hu, &hk));
        let up_gpu = t_gpu(&|| gpu.leapfrog_update(&hk, &hu, &hw, 1e-9, 0.0, &src));
        let ms = |t: f64| format!("{:.3} ms", 1e3 * t);
        let best_gpu = k_dense.min(k_fact) + up_gpu;
        println!(
            "| {target} | {} | {n_dof} | {} | {} | {} | {} | {} | {} | {} ({:.1}×) |",
            sp.num_elements(),
            ms(k_cpu),
            ms(k_dense),
            ms(k_fact),
            ms(up_cpu),
            ms(up_gpu),
            ms(k_cpu + up_cpu),
            ms(best_gpu),
            (k_cpu + up_cpu) / best_gpu
        );
    }
}
