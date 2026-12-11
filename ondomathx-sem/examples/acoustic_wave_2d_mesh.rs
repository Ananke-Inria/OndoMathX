//! Acoustic wave in a 2D domain read from a Gmsh file, excited by a source.
//!
//! From the C++ example `core/Testing/FESpace/AcousticWave_2D_Mesh.cpp`, with
//! the mesh refined once and the source moved close to the wall, as in the
//! whispering gallery (`acoustic_wave_circle`):
//! ```text
//!   ∂²u/∂t² − div(A ∇u) = s(x) g(t)   in the "potatoe" domain,   A ∇u · n = 0 on the boundary,
//!   A = diag(2, 1),   s = Gaussian of width σ = 0.0175 at (−1.604, 1.224),
//!   g = Ricker wavelet of peak frequency f0 = 10, delay t0 = 0.14,
//! ```
//! with spectral elements of order 6 and the leapfrog scheme in time. The
//! source sits 3σ = 0.0525 from the leftmost point of the wall
//! (−1.656, 1.224) (the gallery's 0.3 m is 3.5σ).
//!
//! The frequency and the order were chosen by comparing, at the mesh
//! vertices at t = 10, with order 8 on the same mesh (relative L² error, the
//! source width scaled as σ = 0.175 / f0): f0 = 7: order 4 8.5 %, order 6
//! 1.4 %; f0 = 10: order 4 21 %, order 6 3.7 %; f0 = 14: order 6 12 %. The C++
//! example's f0 = 7 at order 4 is already the least accurate of the
//! affordable choices; order 6 at f0 = 10 takes 7.3 s instead of 3.1 s
//! (14 084 steps of 7.1·10⁻⁴, 118 201 degrees of freedom).
//!
//! The mesh, read from a Gmsh file, is refined once (`uniform_refine`: every
//! quadrangle into 4, h / 2): 0.044 along the wall instead of 0.088. The
//! boundary is the file's polygon; refining it does not curve it.
//!
//! ```text
//! cargo run --release --example acoustic_wave_2d_mesh [-- path/to/mesh.msh]
//! ```
//! The default mesh is ondomathx-mesh's asset `Potatoe.msh` (for another
//! mesh, move `x_source`). Output in `out/acoustic_wave_2d_mesh/`
//! (git-ignored): the refined mesh for Vizir (`.mesh`), and every 0.1 time
//! unit a snapshot for Vizir (binary `.solb`).

use std::time::Instant;

use ondomathx_mesh::mesh::{Mesh, UnstructuredMesh};
use ondomathx_toolbox::field::Constant;
use ondomathx_sem::kernels::AnisotropicAcoustic;
use ondomathx_sem::{Iso2, Numbering, Space, VizirWriter};

use ondomathx_toolbox::io_vizir::write_sols;
use ondomathx_toolbox::io_vtk::Encoding;
use ondomathx_toolbox::signals::{gaussian, ricker};
use ondomathx_toolbox::lal;

fn main() {
    // 0. The source: a Gaussian of width σ close to the wall.
    let x_source = [-1.604, 1.224];
    let sigma = 0.0175;
    let (f0, t0) = (10.0, 0.14); // Ricker peak frequency and delay

    // 1. The mesh: read from a Gmsh file (`ondomathx-mesh`), then refined
    //    once (h / 2). The space uses its quadrangles; the labelled boundary
    //    edges are not needed here.
    let file = std::env::args().nth(1).unwrap_or_else(|| {
        concat!(env!("CARGO_MANIFEST_DIR"), "/../ondomathx-mesh/assets/Potatoe.msh").to_string()
    });
    let coarse = UnstructuredMesh::new_from_msh(&file).unwrap_or_else(|e| panic!("{file}: {e}"));
    let (mesh, _) = coarse.uniform_refine();

    // 2. The space: Gauss–Lobatto elements of order 6 (7 points per direction),
    //    continuous across the elements.
    let space = Space::<2, Iso2<7>>::new(&mesh, Numbering::Continuous);
    println!(
        "{} elements, {} degrees of freedom",
        space.num_elements(),
        space.num_dofs()
    );

    // 3. The physics: the stiffness ∫ (A ∇u)·∇v and the mass ∫ u v (density 1).
    //    The mass is diagonal (mass lumping): its inverse is a vector.
    let stiffness = AnisotropicAcoustic {
        a: [[2.0, 0.0], [0.0, 1.0]],
    };
    let density = Constant(1.0);
    let inv_mass = space.inverse_mass(&density);

    // 4. The time step: 95 % of the stability limit 2 / √λ_max(M⁻¹K), with
    //    λ_max estimated by power iteration.
    let m_dg = space.mass_dg(&density); // the mass per node copy, for ⟨·, ·⟩_M
    let eig = lal::power_iteration(
        |y| inv_mass.apply::<1>(y),                        // y ← M⁻¹ y
        |x, y| space.mlt_assembled::<1>(&stiffness, x, y), // y ← K x
        |a, b| space.mass_inner::<1>(&m_dg, a, b),         // ⟨a, b⟩_M
        space.start_vector::<1>(),
        1e-3,
        5000,
    );
    let dt = 0.95 * 2.0 / eig.lambda.sqrt(); // 95 % of the leapfrog limit 2 / √λ_max
    let t_end = 10.0;
    let steps = (t_end / dt).ceil() as usize;
    println!(
        "dt = {dt:.4e} ({} power iterations), {steps} steps",
        eig.n_iter
    );

    // 5. The source s(x) g(t): s = exp(−|x − x_s|² / 2σ²). The load vector
    //    F = ∫ s φ_i is computed once; `source` = M⁻¹F, so that each step adds
    //    dt² g(t) M⁻¹F.
    let mut source = space.load_dg::<1>(|x| {
        let r = (x[0] - x_source[0]).hypot(x[1] - x_source[1]);
        [gaussian(r, 2.0 * sigma * sigma)]
    });
    space.sum_shared::<1>(&mut source); // assemble: sum the copies of shared nodes
    inv_mass.apply::<1>(&mut source);

    // 6. The output: the mesh once, snapshots every 0.1.
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("out/acoustic_wave_2d_mesh");
    std::fs::create_dir_all(&dir).unwrap();
    mesh.write_mesh(dir.join("acoustic_wave_2d_mesh.mesh").to_str().unwrap())
        .unwrap();
    let vizir = VizirWriter::with_encoding(&space, &mesh, Encoding::Binary);
    let output_every = (0.1 / dt).floor() as usize;

    // 7. The leapfrog scheme, u(0) = u'(0) = 0:
    //    uⁿ⁺¹ = 2uⁿ − uⁿ⁻¹ − dt² M⁻¹K uⁿ + dt² g(tⁿ) M⁻¹F.
    //    Vectors hold the values at the nodes of every element (a node shared
    //    by several elements has one copy per element).
    let n = space.num_dg_dofs();
    let mut u_prev = vec![0.0; n]; // uⁿ⁻¹
    let mut u_now = vec![0.0; n]; // uⁿ
    let mut ku = vec![0.0; n]; // M⁻¹K uⁿ
    // M⁻¹ as one value per node, fused into the update below.
    let inv_diag = inv_mass.diagonal().unwrap();
    let mut n_out = 0;
    let start = Instant::now();
    for step in 0..steps {
        let t = step as f64 * dt;
        space.mlt_assembled::<1>(&stiffness, &u_now, &mut ku); // K uⁿ, assembled
        let g = ricker(t, f0, t0);
        // uⁿ⁺¹ = 2uⁿ − uⁿ⁻¹ − dt² M⁻¹K uⁿ + dt² g M⁻¹f in one pass, written into
        // u_prev (uⁿ⁻¹ is no longer needed), then swapped.
        space.axpby_diag::<1>(2.0, &u_now, -1.0, &mut u_prev, -dt * dt, inv_diag, &ku, Some((dt * dt * g, &source)));
        std::mem::swap(&mut u_prev, &mut u_now);

        if step > 0 && step % output_every == 0 {
            vizir
                .write(
                    dir.join(format!("acoustic_wave_2d_mesh.{n_out:05}.solb")),
                    &u_now,
                    1,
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
    let sols: Vec<String> = (0..n_out).map(|k| format!("acoustic_wave_2d_mesh.{k:05}.solb")).collect();
    write_sols(dir.join("acoustic_wave_2d_mesh.sols"), &sols).unwrap();
    println!("cd {} && vizir4 -in acoustic_wave_2d_mesh.mesh -sol acoustic_wave_2d_mesh.00000.solb -sols acoustic_wave_2d_mesh.sols", dir.display());
}
