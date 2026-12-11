//! Acoustic and gravity waves in an ocean over a sloping seabed, excited
//! from the seabed.
//!
//! In adimensional variables, the velocity potential φ of a barotropic
//! fluid solves
//! ```text
//!   (ρ/c²) ∂²φ/∂t² + (dρ/c²) ∂φ/∂t − div(ρ ∇φ) = 0   in Ω,
//!   (ρ/δ²) ∂²φ/∂t² + ρ ∂φ/∂n = 0                      on the surface z = 2,
//!   ρ ∂φ/∂n = ρ f(x) g(t)                             on the seabed,
//! ```
//! with `ρ = exp(δ² z / (c² Lz))`, `c = 1`, `δ² = 0.006`, a damping `d(x)` in
//! the lateral absorbing layers `x < 5` and `x > 12`, `f` a C∞ bump of
//! radius 1 around `x = 8.2` (on the linear part of the slope, between
//! the layers), `g` a Ricker wavelet. The free-surface condition (gravity)
//! adds a mass on the surface: `M = M_Ω(ρ/c²) + M_surface(ρ/δ²)`.
//!
//! Domain: the unit square mapped to `x ∈ [0, 17]`, `z ∈ [topo(x), 2]`
//! (seabed from depth 0.667 on the left to 2 on the right), spectral
//! elements of order 4 on 80 × 10 quadrangles. Damped leapfrog in time,
//! ```text
//!   (M + dt/2 D) φⁿ⁺¹ = 2M φⁿ − (M − dt/2 D) φⁿ⁻¹ − dt² K φⁿ + dt² g(tⁿ) S,
//! ```
//! all matrices but `K` diagonal (mass lumping). Surface and seabed terms
//! use the facet spaces of the boundary (`Space::facet_space`).
//!
//! ```text
//! cargo run --release --example wave_in_ocean
//! ```
//! Output in `out/wave_in_ocean/` (git-ignored): the mesh for Vizir
//! (`.mesh`) and every 10 time units a snapshot of φ for ParaView (`.vtk`)
//! and for Vizir (`.sol`): 51 snapshots.

use std::f64::consts::PI;
use std::time::Instant;

use ondomathx_mesh::diffeomorphism::Diffeomorphism;
use ondomathx_mesh::mesh::square::Square;
use ondomathx_mesh::mesh::Mesh;
use ondomathx_sem::kernels::AcousticStiffness;
use ondomathx_sem::{Iso2, Numbering, Space, VizirWriter, VtkField, VtkWriter};
use ondomathx_toolbox::field::Function;
use ondomathx_toolbox::io_vizir::write_sols;
use ondomathx_toolbox::lal;
use ondomathx_toolbox::signals::{bump, ricker};

/// Adimensional number δ² = Ma²/Fr² = gH/C² (H = 1500 m, C = 1500 m/s, g = 10).
const DELTA2: f64 = 0.006;
/// Sound speed (1500 m/s).
const C: f64 = 1.0;
/// Length and height of the domain.
const LX: f64 = 17.0;
const LZ: f64 = 2.0;

/// The seabed: flat at depth 0.667 for x < 5, a slope from x = 6 to 10.4,
/// flat at depth 2 for x > 11.4, joined by quartics.
fn topo(x: f64) -> f64 {
    if x <= 5.0 {
        1.333
    } else if x < 6.0 {
        109.33068519 - 80.22685185 * x + 22.21666667 * x.powi(2) - 2.71537037 * x.powi(3)
            + 0.12342593 * x.powi(4)
    } else if x <= 10.4 {
        -0.24685185 * x + 2.69068519
    } else if x < 11.4 {
        -1718.89283654 + 635.20116025 * x - 87.80026671 * x.powi(2) + 5.38137037 * x.powi(3)
            - 0.12342593 * x.powi(4)
    } else {
        0.0
    }
}

/// Derivative of [`topo`].
fn topo_dx(x: f64) -> f64 {
    if x <= 5.0 {
        0.0
    } else if x < 6.0 {
        -80.22685185 + 44.43333333 * x - 8.14611111 * x.powi(2) + 0.49370370 * x.powi(3)
    } else if x <= 10.4 {
        -0.24685185
    } else if x < 11.4 {
        635.20116025 - 175.60053342 * x + 16.14411112 * x.powi(2) - 0.49370370 * x.powi(3)
    } else {
        0.0
    }
}

/// The map of the unit square onto the ocean: `(LX·p, p_z·LZ + (1 − p_z)·topo)`.
fn ocean_map() -> Diffeomorphism {
    Diffeomorphism {
        inner_dim: 2,
        outer_dim: 2,
        params: vec![],
        diffeo: |_, p, q| {
            let x = LX * p[0];
            q[0] = x;
            q[1] = p[1] * LZ + (1.0 - p[1]) * topo(x);
        },
        grad_diffeo: |_, p, g| {
            let x = LX * p[0];
            g[0] = LX;
            g[1] = 0.0;
            g[2] = (1.0 - p[1]) * LX * topo_dx(x);
            g[3] = LZ - topo(x);
        },
        inner_deformation: None,
    }
}

/// Density of the barotropic fluid at height z.
fn rho(z: f64) -> f64 {
    (DELTA2 * z / (C * C * LZ)).exp()
}

/// Damping of the lateral absorbing layers (x < 5 and x > 12).
fn damping(x: f64) -> f64 {
    if x <= 5.0 {
        (x - 5.0).powi(2)
    } else if x >= LX - 5.0 {
        (x - (LX - 5.0)).powi(2)
    } else {
        0.0
    }
}

fn main() {
    // 1. The mesh: the unit square cut into 80 × 10 quadrangles, mapped onto
    //    the ocean by the exact map. Labels of the boundary: 0 the seabed,
    //    2 the surface.
    let mesh = Square::new([0.0, 0.0], 1.0, 1.0, 80, 10, Some(ocean_map()), None);

    // 2. The space: order 4, continuous; and the spaces on the surface and
    //    on the seabed, with their links to the volume (`extend_add` adds a
    //    facet vector into a volume one).
    let space = Space::<2, Iso2<5>>::new(&mesh, Numbering::Continuous);
    let surface_edges = mesh.select_elements_with_label(1, |_, label| label == 2);
    let seabed_edges = mesh.select_elements_with_label(1, |_, label| label == 0);
    let (surface, to_surface) = space.facet_space(&mesh, &surface_edges);
    let (seabed, to_seabed) = space.facet_space(&mesh, &seabed_edges);
    println!(
        "{} elements, {} degrees of freedom ({} on the surface, {} on the seabed)",
        space.num_elements(),
        space.num_dofs(),
        surface.num_dofs(),
        seabed.num_dofs()
    );

    // 3. The physics. K is applied without assembly; M, D and S are
    //    diagonal and stored as one value per node copy (`_dg`), then
    //    summed over the elements sharing a node (`sum_shared`).

    // 3.1 The stiffness K: ∫ ρ ∇φ·∇ψ (the kernel takes 1/ρ).
    let stiffness = AcousticStiffness {
        rho: Function(|x: &[f64]| 1.0 / rho(x[1])),
    };

    // 3.2 The mass M: the volume mass ∫ ρ/c² φ ψ plus the surface mass
    //     ∫ ρ/δ² φ ψ, added into the volume vector by `extend_add`.
    //     `m_dg` (before the sum) gives the M inner product used by the
    //     power iteration; `m` (after it) is the diagonal of M.
    let mut m_dg = space.mass_dg(&Function(|x: &[f64]| rho(x[1]) / (C * C)));
    let m_surface = surface.mass_dg(&Function(|x: &[f64]| rho(x[1]) / DELTA2));
    to_surface.extend_add::<1>(&m_surface, &mut m_dg);
    let mut m = m_dg.clone();
    space.sum_shared::<1>(&mut m);

    // 3.3 The damping D of the absorbing layers: ∫ d ρ/c² φ ψ.
    let mut d = space.mass_dg(&Function(|x: &[f64]| damping(x[0]) * rho(x[1]) / (C * C)));
    space.sum_shared::<1>(&mut d);

    // 3.4 The seabed source: S = ∫ ρ f ψ on the seabed, f a C∞ bump of
    //     radius 1 around x = 8.2 (the middle of the linear slope, whose
    //     support [7.2, 9.2] lies on it), added into the volume vector by
    //     `extend_add`; and its time signal g, a Ricker wavelet of peak
    //     frequency f0 = √0.02/π ≈ 0.045 centred at t = 4, scaled by −0.04.
    let mut source = vec![0.0; space.num_dg_dofs()];
    let s_seabed = seabed.load_dg::<1>(|x| [rho(x[1]) * bump([x[0]], [8.2], 1.0, 10.0)]);
    to_seabed.extend_add::<1>(&s_seabed, &mut source);
    space.sum_shared::<1>(&mut source);
    let f0 = 0.02_f64.sqrt() / PI;
    let g = |t: f64| -0.04 * ricker(t, f0, 4.0);

    // 4. The time step: 95 % of the stability limit 2 / √λ_max(M⁻¹K), with
    //    λ_max by power iteration (M includes the surface mass).
    let eig = lal::power_iteration(
        |y| y.iter_mut().zip(&m).for_each(|(v, mi)| *v /= mi),
        |x, y| space.mlt_assembled::<1>(&stiffness, x, y),
        |a, b| space.mass_inner::<1>(&m_dg, a, b),
        space.start_vector::<1>(),
        1e-3,
        5000,
    );
    let dt = 0.95 * 2.0 / eig.lambda.sqrt();
    let t_end = 500.0;
    let steps = (t_end / dt).ceil() as usize;
    println!(
        "λ_max = {:.10e} ({} power iterations), dt = {dt:.10e}, {steps} steps",
        eig.lambda, eig.n_iter
    );

    // 5. Computation of the inverse of the "damped" mass matrix
    //      (M + dt/2 D) φⁿ⁺¹ = 2M φⁿ − (M − dt/2 D) φⁿ⁻¹ − dt² (K φⁿ − g(tⁿ) S):
    //    M and D are diagonal, so (M + dt/2 D)⁻¹ is one value per node.
    let inv_p: Vec<f64> = m
        .iter()
        .zip(&d)
        .map(|(m, d)| 1.0 / (m + 0.5 * dt * d))
        .collect();

    // 6. The initial state: at rest, φ⁰ = φ⁻¹ = 0; and the vector of K φⁿ.
    let n = space.num_dg_dofs();
    let mut phi_prev = vec![0.0; n]; // φⁿ⁻¹
    let mut phi_now = vec![0.0; n]; // φⁿ
    let mut k_phi = vec![0.0; n];

    // 7. The output: the mesh once, snapshots every 10 time units.
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("out/wave_in_ocean");
    std::fs::create_dir_all(&dir).unwrap();
    mesh.write_mesh(dir.join("wave_in_ocean.mesh").to_str().unwrap())
        .unwrap();
    let vtk = VtkWriter::new(&space);
    let vizir = VizirWriter::new(&space, &mesh);
    let output_every = (10.0 / dt).floor() as usize;

    // 8. The time loop: one step of the damped leapfrog, node by node,
    //      φⁿ⁺¹ = (2M φⁿ − (M − dt/2 D) φⁿ⁻¹ − dt² (K φⁿ − g(tⁿ) S)) / (M + dt/2 D),
    //    written into φⁿ⁻¹ (no longer needed), then swapped.
    let mut n_out = 0;
    let start = Instant::now();
    for step in 0..steps {
        space.mlt_assembled::<1>(&stiffness, &phi_now, &mut k_phi); // K φⁿ, assembled
        let gt = g(dt * step as f64);
        for i in 0..n {
            phi_prev[i] = inv_p[i]
                * (2.0 * m[i] * phi_now[i]
                    - (m[i] - 0.5 * dt * d[i]) * phi_prev[i]
                    - dt * dt * (k_phi[i] - gt * source[i]));
        }
        std::mem::swap(&mut phi_prev, &mut phi_now);

        // A snapshot of the new φ at the steps 0, F, 2F, …
        if step % output_every == 0 {
            let field = VtkField {
                name: "phi",
                components: 1,
                data: &phi_now,
            };
            vtk.write(dir.join(format!("wave_in_ocean.{n_out}.vtk")), &[field])
                .unwrap();
            vizir
                .write(
                    dir.join(format!("wave_in_ocean.{n_out:05}.sol")),
                    &phi_now,
                    1,
                )
                .unwrap();
            n_out += 1;
        }
    }

    // 9. Timing.
    let elapsed = start.elapsed().as_secs_f64();
    println!(
        "{steps} steps in {elapsed:.3} s ({:.3} ms/step), {n_out} snapshots in {}",
        1e3 * elapsed / steps as f64,
        dir.display()
    );

    // 10. Vizir: the time series (`.sols`) and the command that opens it.
    let sols: Vec<String> = (0..n_out)
        .map(|k| format!("wave_in_ocean.{k:05}.sol"))
        .collect();
    write_sols(dir.join("wave_in_ocean.sols"), &sols).unwrap();
    println!("cd {} && vizir4 -in wave_in_ocean.mesh -sol wave_in_ocean.00000.sol -sols wave_in_ocean.sols", dir.display());
}
