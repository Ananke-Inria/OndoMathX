//! The whispering gallery of St Paul's Cathedral: a 2D horizontal section at
//! the height of the gallery (about 30 m), a disc of radius R = 16.82 m
//! (diameter 33.64 m) with a rigid wall,
//! ```text
//!   ∂²u/∂t² − c² Δu = s(x) g(t)   in the disc,   ∂u/∂n = 0 on the wall,
//!   c = 343 m/s,   s = Gaussian of width σ = 0.08575 m at (16.52, 0), 0.3 m from the wall,
//!   g = Ricker wavelet of peak frequency f0 = 400 Hz, delay t0 = 3.75 ms,
//! ```
//! from rest, until T = 0.25 s (a lap along the wall takes 0.308 s, a
//! crossing of the diameter 0.098 s), with spectral elements of order 4 and
//! the leapfrog scheme in time.
//!
//! The disc is `ondomathx-mesh`'s `Circle` (a square core and four curved
//! arms). Its arms follow the exact circle map, which the space stores at
//! every node ("mapped" elements), so the wall is exact. The mesh is not
//! uniform: the arms' cells are longest along the wall, where the waves of
//! the gallery travel. `Circle(n = 579)` makes them h = 0.137 m there (the
//! setup's h = 4·λ_min/10, λ_min = c / f_max = 0.343 m at f_max = 1 kHz: 10
//! points per wavelength at order 4), and 0.05–0.06 m inside: 186 245
//! elements, 2 981 465 degrees of freedom, 23 537 time steps of 1.06·10⁻⁵ s
//! (about 1.6 min).
//!
//! ```text
//! cargo run --release --example acoustic_wave_circle
//! ```
//! Output in `out/acoustic_wave_circle/` (git-ignored): the mesh for Vizir
//! (`.mesh`, curved Q2 elements), and every 0.0125 s a snapshot for Vizir
//! (binary `.solb`): 20 snapshots, about 0.75 GB. No ParaView output: a legacy
//! `.vtk` repeats the whole geometry in every file (220 MB per snapshot here).

use std::time::Instant;

use ondomathx_mesh::mesh::circle::Circle;
use ondomathx_mesh::mesh::Mesh;
use ondomathx_toolbox::field::Constant;
use ondomathx_sem::kernels::AcousticStiffness;
use ondomathx_sem::{Iso2, Numbering, Space, VizirWriter};

use ondomathx_toolbox::io_vizir::write_sols;
use ondomathx_toolbox::io_vtk::Encoding;
use ondomathx_toolbox::signals::{gaussian, ricker};
use ondomathx_toolbox::lal;

fn main() {
    // 0. The setup (SI units).
    let radius = 16.82; // radius of the gallery (m)
    let c = 343.0; // speed of sound (m/s)
    let x_source = [16.52, 0.0]; // source position (m)
    let sigma = 0.08575; // width of the Gaussian source (m)
    let (f0, t0) = (400.0, 0.00375); // Ricker peak frequency (Hz) and delay (s)
    let t_end = 0.25; // final time (s)
    let dt_out = 0.0125; // time between snapshots (s)

    // 1. The mesh: the disc of radius R (`ondomathx-mesh`), Q2 elements for the
    //    Vizir output; n = 579 cells across a diameter gives cells of 0.137 m
    //    along the wall.
    let mesh = Circle::new([0.0, 0.0], radius, 579, None, Some(true));

    // 2. The space: Gauss–Lobatto elements of order 4 (5 points per direction),
    //    continuous across the elements.
    let space = Space::<2, Iso2<5>>::new(&mesh, Numbering::Continuous);
    println!(
        "{} elements, {} degrees of freedom",
        space.num_elements(),
        space.num_dofs()
    );

    // 3. The physics: the stiffness ∫ c² ∇u·∇v (the kernel's flux ∇u/ρ with
    //    ρ = 1/c²) and the mass ∫ u v. The mass is diagonal (mass lumping):
    //    its inverse is a vector.
    let stiffness = AcousticStiffness {
        rho: Constant(1.0 / (c * c)),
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
    let steps = (t_end / dt).ceil() as usize;
    println!(
        "dt = {dt:.4e} s ({} power iterations), {steps} steps",
        eig.n_iter
    );

    // 5. The source s(x) g(t): s = exp(−|x − x_s|² / 2σ²), the Gaussian of
    //    standard deviation σ. The load vector F = ∫ s φ_i is computed once;
    //    `source` = M⁻¹F, so that each step adds dt² g(t) M⁻¹F.
    let mut source = space.load_dg::<1>(|x| {
        let r = (x[0] - x_source[0]).hypot(x[1] - x_source[1]);
        [gaussian(r, 2.0 * sigma * sigma)]
    });
    space.sum_shared::<1>(&mut source); // assemble: sum the copies of shared nodes
    inv_mass.apply::<1>(&mut source);

    // 6. The output: the mesh once, a snapshot every dt_out.
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("out/acoustic_wave_circle");
    std::fs::create_dir_all(&dir).unwrap();
    mesh.write_mesh(dir.join("acoustic_wave_circle.mesh").to_str().unwrap())
        .unwrap();
    let vizir = VizirWriter::with_encoding(&space, &mesh, Encoding::Binary);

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

        // u_now is now u at t + dt: a snapshot when t + dt reaches the next
        // multiple of dt_out (to within dt/2).
        if (step + 1) as f64 * dt >= (n_out + 1) as f64 * dt_out - 0.5 * dt {
            vizir
                .write(
                    dir.join(format!("acoustic_wave_circle.{n_out:05}.solb")),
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
    let sols: Vec<String> = (0..n_out).map(|k| format!("acoustic_wave_circle.{k:05}.solb")).collect();
    write_sols(dir.join("acoustic_wave_circle.sols"), &sols).unwrap();
    println!("cd {} && vizir4 -in acoustic_wave_circle.mesh -sol acoustic_wave_circle.00000.solb -sols acoustic_wave_circle.sols", dir.display());
}
