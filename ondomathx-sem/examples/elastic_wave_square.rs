//! Elastic wave in a square, excited by a source.
//!
//! ```text
//!   ρ ∂²u/∂t² − div σ(u) = f(x) g(t)   in [0, 1]²,   σ(u)·n = 0 on the boundary,
//!   σ(u) = λ tr(ε(u)) I + 2μ ε(u),   ρ = 1, λ = 2, μ = 1,
//!   f = (bump, 0) at the centre,   g = Ricker wavelet,
//! ```
//! with spectral elements of order 4 on 40 × 40 quadrangles and the leapfrog
//! scheme in time.
//!
//! ```text
//! cargo run --release --example elastic_wave_square
//! ```
//! Output in `out/elastic_wave_square/` (git-ignored): the mesh for Vizir
//! (`.mesh`), and every 0.1 time unit the displacement for ParaView (`.vtk`)
//! and for Vizir (`.sol`).

use std::time::Instant;

use ondomathx_mesh::mesh::square::Square;
use ondomathx_mesh::mesh::Mesh;
use ondomathx_toolbox::field::Constant;
use ondomathx_sem::kernels::IsotropicElastic;
use ondomathx_sem::{Iso2, Numbering, Space, VizirWriter, VtkField, VtkWriter};

use ondomathx_toolbox::io_vizir::write_sols;
use ondomathx_toolbox::signals::{bump, ricker};
use ondomathx_toolbox::lal;

fn main() {
    // 1. The mesh: [0, 1]² cut into 40 × 40 quadrangles (`ondomathx-mesh`).
    let mesh = Square::new([0.0, 0.0], 1.0, 1.0, 40, 40, None, None);

    // 2. The space: Gauss–Lobatto elements of order 4 (5 points per direction),
    //    continuous across the elements. The displacement has 2 components.
    let space = Space::<2, Iso2<5>>::new(&mesh, Numbering::Continuous);
    println!(
        "{} elements, {} nodes, {} degrees of freedom",
        space.num_elements(),
        space.num_dofs(),
        2 * space.num_dofs()
    );

    // 3. The physics: the stiffness ∫ σ(u) : ε(v) and the mass ∫ ρ u·v. The
    //    mass is diagonal (mass lumping): its inverse is a vector.
    let stiffness = IsotropicElastic {
        lambda: Constant(2.0),
        mu: Constant(1.0),
    };
    let density = Constant(1.0);
    let inv_mass = space.inverse_mass(&density);

    // 4. The time step: 95 % of the stability limit 2 / √λ_max(M⁻¹K), with
    //    λ_max estimated by power iteration.
    let m_dg = space.mass_dg(&density); // the mass per node copy, for ⟨·, ·⟩_M
    let eig = lal::power_iteration(
        |y| inv_mass.apply::<2>(y),                        // y ← M⁻¹ y
        |x, y| space.mlt_assembled::<2>(&stiffness, x, y), // y ← K x
        |a, b| space.mass_inner::<2>(&m_dg, a, b),         // ⟨a, b⟩_M
        space.start_vector::<2>(),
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

    // 5. The source f(x) g(t), along x. The load vector F = ∫ f·φ_i is computed
    //    once; `source` = M⁻¹F, so that each step adds dt² g(t) M⁻¹F.
    let mut source = space.load_dg::<2>(|x| [bump(x, [0.5, 0.5], 0.1, 1.0), 0.0]);
    space.sum_shared::<2>(&mut source); // assemble: sum the copies of shared nodes
    inv_mass.apply::<2>(&mut source);

    // 6. The output: the mesh once, snapshots every 0.1.
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("out/elastic_wave_square");
    std::fs::create_dir_all(&dir).unwrap();
    mesh.write_mesh(dir.join("elastic_wave_square.mesh").to_str().unwrap())
        .unwrap();
    let vtk = VtkWriter::new(&space);
    let vizir = VizirWriter::new(&space, &mesh);
    let output_every = (0.1 / dt).floor() as usize;

    // 7. The leapfrog scheme, u(0) = u'(0) = 0:
    //    uⁿ⁺¹ = 2uⁿ − uⁿ⁻¹ − dt² M⁻¹K uⁿ + dt² g(tⁿ) M⁻¹F.
    //    Vectors hold, element by element, the x components at the nodes then
    //    the y components (a node shared by several elements has one copy per
    //    element).
    let n = 2 * space.num_dg_dofs();
    let mut u_prev = vec![0.0; n]; // uⁿ⁻¹
    let mut u_now = vec![0.0; n]; // uⁿ
    let mut ku = vec![0.0; n]; // M⁻¹K uⁿ
    // M⁻¹ as one value per node, fused into the update below.
    let inv_diag = inv_mass.diagonal().unwrap();
    let mut n_out = 0;
    let start = Instant::now();
    for step in 0..steps {
        let t = step as f64 * dt;
        space.mlt_assembled::<2>(&stiffness, &u_now, &mut ku); // K uⁿ, assembled
        let g = ricker(t, 7.0, 0.2);
        // uⁿ⁺¹ = 2uⁿ − uⁿ⁻¹ − dt² M⁻¹K uⁿ + dt² g M⁻¹f in one pass, written into
        // u_prev (uⁿ⁻¹ is no longer needed), then swapped.
        space.axpby_diag::<2>(2.0, &u_now, -1.0, &mut u_prev, -dt * dt, inv_diag, &ku, Some((dt * dt * g, &source)));
        std::mem::swap(&mut u_prev, &mut u_now);

        if step > 0 && step % output_every == 0 {
            let field = VtkField {
                name: "u",
                components: 2,
                data: &u_now,
            };
            vtk.write(
                dir.join(format!("elastic_wave_square.{n_out}.vtk")),
                &[field],
            )
            .unwrap();
            vizir
                .write(
                    dir.join(format!("elastic_wave_square.{n_out:05}.sol")),
                    &u_now,
                    2,
                )
                .unwrap();
            n_out += 1;
        }
    }

    // 8. Timing.
    let elapsed = start.elapsed().as_secs_f64();
    println!(
        "{steps} steps in {elapsed:.3} s ({:.3} ms/step), {n_out} snapshots in {}",
        1e3 * elapsed / steps as f64,
        dir.display()
    );

    // 9. Vizir: the time series (`.sols`) and the command that opens it.
    let sols: Vec<String> = (0..n_out).map(|k| format!("elastic_wave_square.{k:05}.sol")).collect();
    write_sols(dir.join("elastic_wave_square.sols"), &sols).unwrap();
    println!("cd {} && vizir4 -in elastic_wave_square.mesh -sol elastic_wave_square.00000.sol -sols elastic_wave_square.sols", dir.display());
}
