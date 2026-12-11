//! Elastic wave in a cube, excited by a source: the GPU version of
//! `ondomathx-sem`'s `elastic_wave_cube` (same problem, same output format).
//!
//! ```text
//!   ρ ∂²u/∂t² − div σ(u) = f(x) g(t)   in [0, 1]³,   σ(u)·n = 0 on the boundary,
//!   σ(u) = λ tr(ε(u)) I + 2μ ε(u),   ρ = 1, λ = 2, μ = 1,
//!   f = (bump, 0, 0) at the centre,   g = Ricker wavelet,
//! ```
//! with spectral elements of order 4 on 20 × 20 × 20 hexahedra and the
//! leapfrog scheme in time. The setup (mesh, space, mass, source, time step)
//! runs on the CPU in f64 with `ondomathx-sem`; the time loop runs on the GPU
//! in f32 ([`GpuSpace`]: the element product, then the shared-DoF sum fused
//! with the update).
//!
//! ```text
//! cargo run --release --example elastic_wave_cube
//! ```
//! Output in `out/elastic_wave_cube/` (git-ignored): every 0.1 time unit the
//! displacement for ParaView (binary `.vtk`, written by `ondomathx-sem`'s
//! `VtkWriter` from the snapshot read back from the GPU).

use std::time::Instant;

use ondomathx_mesh::mesh::cube::Cube;
use ondomathx_sem::kernels::IsotropicElastic;
use ondomathx_sem::{Iso3, Numbering, Space, VtkField, VtkWriter};
use ondomathx_sem_gpu::GpuSpace;
use ondomathx_toolbox::field::Constant;
use ondomathx_toolbox::io_vtk::Encoding;
use ondomathx_toolbox::signals::{bump, ricker};
use ondomathx_toolbox::lal;

fn main() {
    // 0. CPU threads for the setup: 10, the performance cores of an M4 Pro.
    rayon::ThreadPoolBuilder::new().num_threads(10).build_global().unwrap();

    // 1. The mesh: [0, 1]³ cut into 20 × 20 × 20 hexahedra (`ondomathx-mesh`).
    let mesh = Cube::new([0.0, 0.0, 0.0], 1.0, 1.0, 1.0, 20, 20, 20, None, None);

    // 2. The space: Gauss–Lobatto elements of order 4 (5 points per direction),
    //    continuous across the elements. The displacement has 3 components.
    let space = Space::<3, Iso3<5>>::new(&mesh, Numbering::Continuous);
    println!(
        "{} elements, {} nodes, {} degrees of freedom",
        space.num_elements(),
        space.num_dofs(),
        3 * space.num_dofs()
    );

    // 3. The physics on the CPU (f64): the stiffness ∫ σ(u) : ε(v) (for the
    //    time step) and the lumped mass ∫ ρ u·v, whose inverse is a vector.
    let (lambda, mu) = (2.0, 1.0);
    let stiffness = IsotropicElastic {
        lambda: Constant(lambda),
        mu: Constant(mu),
    };
    let density = Constant(1.0);
    let inv_mass = space.inverse_mass(&density);

    // 4. The time step: 95 % of the stability limit 2 / √λ_max(M⁻¹K), with
    //    λ_max estimated by power iteration (CPU).
    let m_dg = space.mass_dg(&density); // the mass per node copy, for ⟨·, ·⟩_M
    let eig = lal::power_iteration(
        |y| inv_mass.apply::<3>(y),                        // y ← M⁻¹ y
        |x, y| space.mlt_assembled::<3>(&stiffness, x, y), // y ← K x
        |a, b| space.mass_inner::<3>(&m_dg, a, b),         // ⟨a, b⟩_M
        space.start_vector::<3>(),
        1e-3,
        5000,
    );
    let dt = 0.95 * 2.0 / eig.lambda.sqrt(); // 95 % of the leapfrog limit 2 / √λ_max
    let t_end = 1.0;
    let steps = (t_end / dt).ceil() as usize;
    println!(
        "dt = {dt:.4e} ({} power iterations), {steps} steps",
        eig.n_iter
    );

    // 5. The source f(x) g(t), along x: `source` = M⁻¹F, F = ∫ f·φ_i (CPU).
    let mut source = space.load_dg::<3>(|x| [bump(x, [0.5, 0.5, 0.5], 0.1, 1.0), 0.0, 0.0]);
    space.sum_shared::<3>(&mut source); // assemble: sum the copies of shared nodes
    inv_mass.apply::<3>(&mut source);

    // 6. The GPU: geometry, λ, μ (here the same in every element), copies of
    //    the shared nodes, inverse mass and source per distinct node, uploaded
    //    once in f32.
    let gpu = GpuSpace::elastic(&space, |_| (lambda, mu), inv_mass.diagonal().unwrap());
    let src = gpu.per_node(&source);
    println!("GPU {:?}, element product {:?}", gpu.client().name(), gpu.default_variant());

    // 7. The output: snapshots every 0.1.
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("out/elastic_wave_cube");
    std::fs::create_dir_all(&dir).unwrap();
    let vtk = VtkWriter::with_encoding(&space, Encoding::Binary);
    let output_every = (0.1 / dt).floor() as usize;

    // 8. The leapfrog scheme on the GPU, u(0) = u'(0) = 0:
    //    uⁿ⁺¹ = 2uⁿ − uⁿ⁻¹ − dt² M⁻¹K uⁿ + dt² g(tⁿ) M⁻¹F,
    //    K uⁿ element by element (`mlt_local`), then one pass that sums the
    //    copies of shared nodes and updates (`leapfrog_update`, increment
    //    form: w = uⁿ − uⁿ⁻¹ per node, w ← w + Δ, u ← u + w on every copy).
    //    Vectors stay on the GPU; a snapshot is read back (f32 → f64).
    let (u, w, ku) = (gpu.zeros(), gpu.zeros_per_node(), gpu.zeros());
    // Warm-up, not timed: the first launch of a kernel compiles it. On the
    // zero state with no source, the state stays zero.
    gpu.mlt_local(&u, &ku);
    gpu.leapfrog_update(&ku, &u, &w, dt * dt, 0.0, &src);
    gpu.sync();
    let mut n_out = 0;
    let mut t_out = 0.0;
    let start = Instant::now();
    for step in 0..steps {
        let t = step as f64 * dt;
        let g = ricker(t, 7.0, 0.2);
        gpu.mlt_local(&u, &ku);
        gpu.leapfrog_update(&ku, &u, &w, dt * dt, dt * dt * g, &src);

        if step > 0 && step % output_every == 0 {
            // The queued steps first (they are computation, not output).
            gpu.sync();
            let t0 = Instant::now();
            let snapshot = gpu.download(&u);
            let field = VtkField {
                name: "u",
                components: 3,
                data: &snapshot,
            };
            vtk.write(dir.join(format!("elastic_wave_cube.{n_out}.vtk")), &[field])
                .unwrap();
            t_out += t0.elapsed().as_secs_f64();
            n_out += 1;
        }
    }
    gpu.sync();

    // 9. Timing: the loop, and the part spent reading back and writing.
    let elapsed = start.elapsed().as_secs_f64();
    println!(
        "{steps} steps in {elapsed:.3} s ({:.3} ms/step), {n_out} snapshots in {} ({t_out:.3} s of output)",
        1e3 * elapsed / steps as f64,
        dir.display()
    );
}
