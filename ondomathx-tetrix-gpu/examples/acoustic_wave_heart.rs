//! Scalar acoustic wave on the heart mesh: the GPU version of TetriX's
//! `acoustic_wave_heart` (same problem: P2⁺ elements, leapfrog, a Gaussian
//! source with a Ricker wavelet, T = 30).
//!
//! The setup (mesh, space, mass, source, time step) runs on the CPU in f64
//! with TetriX; the time loop runs on the GPU in f32 ([`GpuP2Plus`]: the
//! element product in TetriX's factorised form, then the shared-DoF sum
//! fused with the update).
//!
//! ```text
//! cargo run --release --example acoustic_wave_heart
//! ```
//! Output in `out/acoustic_wave_heart/` (git-ignored): every time unit a
//! snapshot for ParaView (binary `.vtk`, field `SOLUTION`, written by
//! TetriX's `VtkWriter` from the snapshot read back from the GPU).

use std::time::Instant;

use ondomathx_mesh::mesh::UnstructuredMesh;
use ondomathx_tetrix::io::io_vtk::{VtkField, VtkWriter};
use ondomathx_tetrix::space::p2_plus::P2PlusSpace;
use ondomathx_tetrix_gpu::GpuP2Plus;
use ondomathx_toolbox::field::Constant;
use ondomathx_toolbox::io_vtk::Encoding;
use ondomathx_toolbox::lal;
use ondomathx_toolbox::signals::{gaussian, ricker, ricker_delay};

fn main() {
    // CPU threads for the setup: 10, the performance cores of an M4 Pro.
    rayon::ThreadPoolBuilder::new().num_threads(10).build_global().unwrap();

    // 1. Mesh and P2⁺ space (CPU).
    let mesh = UnstructuredMesh::new_from_mesh(concat!(env!("CARGO_MANIFEST_DIR"), "/../ondomathx-mesh/assets/Heart.mesh"))
        .expect("Failed to load Heart.mesh");
    let sp = P2PlusSpace::new(&mesh);
    let (n_dof, n_dg) = (sp.num_dofs(), sp.num_dg_dofs());
    println!("{} tetrahedra, {n_dof} DoFs, {n_dg} stored values", sp.num_elements());

    // 2. Lumped mass (assembled, one value per DoF).
    let mut mass = vec![0.0; n_dof];
    sp.assemble_mass(&Constant(1.0), &mut mass, 1.0);

    // 3. Source: a Gaussian centred at (20, 70, 70), one value per DoF.
    let src_cg: Vec<f64> = (0..n_dof)
        .map(|i| {
            let x = sp.dof_coordinate(i);
            gaussian(((x[0] - 20.0).powi(2) + (x[1] - 70.0).powi(2) + (x[2] - 70.0).powi(2)).sqrt(), 400.0)
        })
        .collect();

    // 4. Time step: 95 % of 2/√ρ, ρ the spectral radius of M⁻¹K by power
    //    iteration (CPU, as TetriX's example).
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
    let (t_end, output_delta) = (30.0, 1.0);
    let n_steps = (t_end / dt).ceil() as usize;
    let output_freq = (output_delta / dt).ceil() as usize;
    println!("dt = {dt:.6e} ({} power iterations), {n_steps} steps", eig.n_iter);

    // 5. The GPU data, uploaded once in f32.
    let gpu = GpuP2Plus::new(&sp, |_| 1.0, &mass);
    let src = gpu.per_dof(&src_cg);
    println!("GPU {:?}", gpu.client().name());

    // 6. Output.
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("out/acoustic_wave_heart");
    std::fs::create_dir_all(&dir).unwrap();
    let vtk = VtkWriter::with_encoding(&sp, Encoding::Binary);

    // 7. Leapfrog on the GPU, u(0) = u'(0) = 0:
    //    uⁿ⁺¹ = 2uⁿ − uⁿ⁻¹ − dt² M⁻¹K uⁿ + dt² R(tⁿ) src, in its increment
    //    form (w = uⁿ − uⁿ⁻¹ per DoF, w ← w + Δ, u ← u + w on every copy).
    let (u, w, ku) = (gpu.zeros(), gpu.zeros_per_dof(), gpu.zeros());
    // Warm-up, not timed: the first launch of a kernel compiles it (zero
    // state, no source: the state stays zero).
    gpu.mlt_local(&u, &ku);
    gpu.leapfrog_update(&ku, &u, &w, dt * dt, 0.0, &src);
    gpu.sync();
    let (mut n_out, mut t_out) = (0, 0.0);
    let start = Instant::now();
    for i_step in 0..n_steps {
        let rk = ricker(i_step as f64 * dt, 0.20, ricker_delay(0.20));
        gpu.mlt_local(&u, &ku);
        gpu.leapfrog_update(&ku, &u, &w, dt * dt, dt * dt * rk, &src);
        if i_step % output_freq == 0 && i_step > 0 {
            gpu.sync(); // the queued steps first (computation, not output)
            let t0 = Instant::now();
            let snapshot = gpu.download(&u);
            let mut u_cg = vec![0.0; n_dof];
            sp.collect_avg_dg(&snapshot, &mut u_cg);
            let field = VtkField { name: "SOLUTION", components: 1, data: &u_cg };
            vtk.write(dir.join(format!("wave.{n_out:04}.vtk")), &[field]).unwrap();
            t_out += t0.elapsed().as_secs_f64();
            n_out += 1;
        }
    }
    gpu.sync();
    let elapsed = start.elapsed().as_secs_f64();
    println!(
        "{n_steps} steps in {elapsed:.3} s ({:.3} ms/step), {n_out} snapshots in {} ({t_out:.3} s of output)",
        1e3 * elapsed / n_steps as f64,
        dir.display()
    );
}
