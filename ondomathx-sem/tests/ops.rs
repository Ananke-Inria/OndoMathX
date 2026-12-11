mod common;

use common::*;
use ondomathx_toolbox::field::{Constant, Field, PerLabel};
use ondomathx_sem::kernels::{AcousticStiffness, IsotropicElastic};
use ondomathx_sem::{
    Iso2, Iso3, Numbering, PointKernel, Shape, Space, VtkField, VtkWriter,
};
use nalgebra::DMatrix;
use ondomathx_toolbox::lal::{self, dot};

/// Largest generalized eigenvalue of `(K, M)` by a dense solve: the continuous
/// basis is one indicator vector per global node (the shared-DOF sum of a unit
/// vector at its first copy), times `C` components.
fn dense_lambda_max<const D: usize, S: Shape<D>, const C: usize, K: PointKernel<D, C>>(
    space: &Space<D, S>,
    k: &K,
    m_local: &[f64],
) -> f64 {
    dense_lambda_max_of::<D, S, C>(space, |b, y| space.mlt_dg::<C>(k, b, y, 1.0), m_local)
}

/// Same, for any element-local operator `local(x, y)` (`y = A_loc x`, with
/// `⟨b_i, A b_j⟩ = dot(b_i, A_loc b_j)` for continuous `b_i`, `b_j`).
fn dense_lambda_max_of<const D: usize, S: Shape<D>, const C: usize>(
    space: &Space<D, S>,
    local: impl Fn(&[f64], &mut [f64]),
    m_local: &[f64],
) -> f64 {
    let nloc = S::NLOC;
    let n = space.num_dg_dofs();
    // Representatives: the first copy of each global node.
    let mut seen = vec![false; n];
    let mut basis_1 = Vec::new();
    for i in 0..n {
        if seen[i] {
            continue;
        }
        let mut b = vec![0.0; n];
        b[i] = 1.0;
        space.sum_shared::<1>(&mut b);
        for (j, &v) in b.iter().enumerate() {
            if v != 0.0 {
                seen[j] = true;
            }
        }
        basis_1.push(b);
    }
    assert_eq!(basis_1.len(), space.num_dofs());
    let basis: Vec<Vec<f64>> = basis_1
        .iter()
        .flat_map(|b| {
            (0..C).map(move |c| {
                let mut v = vec![0.0; n * C];
                for e in 0..space.num_elements() {
                    for node in 0..nloc {
                        v[e * C * nloc + c * nloc + node] = b[e * nloc + node];
                    }
                }
                v
            })
        })
        .collect();
    let nb = basis.len();
    let kb: Vec<Vec<f64>> = basis
        .iter()
        .map(|b| {
            let mut y = vec![0.0; n * C];
            local(b, &mut y);
            y
        })
        .collect();
    let mdiag: Vec<f64> = basis
        .iter()
        .map(|b| space.mass_inner::<C>(m_local, b, b))
        .collect();
    let a = DMatrix::from_fn(nb, nb, |i, j| {
        dot(&basis[i], &kb[j]) / (mdiag[i] * mdiag[j]).sqrt()
    });
    let a = (&a + a.transpose()) * 0.5;
    a.symmetric_eigen().eigenvalues.max()
}

#[test]
fn mass_dg_and_mass_inner() {
    // f = (x, y(1 + 0.3x)) on [0,2]×[0,1]: area ∫ (1 + 0.3x) = 2.6.
    let mesh = square(4, 3, false, Some(bilinear_2d()));
    let space = Space::<2, Iso2<3>>::new(&mesh, Numbering::Continuous);
    let m = space.mass_dg(&Constant(1.0));
    assert!((m.iter().sum::<f64>() - 2.6).abs() < 1e-12);
    // L² norm of u = x on the straight square: ∫ x² = 8/3 (exact for P ≥ 2).
    let space = Space::<2, Iso2<3>>::new(&square(4, 3, false, None), Numbering::Continuous);
    let m = space.mass_dg(&Constant(1.0));
    let u = space.sample::<1>(|x| [x[0]]);
    assert!((space.mass_inner::<1>(&m, &u, &u) - 8.0 / 3.0).abs() < 1e-12);
    // Two components add up; inverse_mass_dg is 1/Σ_shared(mass_dg).
    let u2 = space.sample::<2>(|x| [x[0], 1.0]);
    assert!((space.mass_inner::<2>(&m, &u2, &u2) - (8.0 / 3.0 + 2.0)).abs() < 1e-12);
    let mut ms = m.clone();
    space.sum_shared::<1>(&mut ms);
    let inv = space
        .inverse_mass(&Constant(1.0))
        .diagonal()
        .unwrap()
        .to_vec();
    assert!(inv
        .iter()
        .zip(&ms)
        .all(|(i, s)| (i * s - 1.0).abs() < 1e-14));
    let mult = space.multiplicity_dg();
    assert_eq!(
        mult.iter().map(|k| 1.0 / k).sum::<f64>().round() as usize,
        space.num_dofs()
    );
}

#[test]
fn apply_and_scale_by() {
    let mesh = square(3, 2, true, Some(bending_2d()));
    let space = Space::<2, Iso2<4>>::new(&mesh, Numbering::Continuous);
    let k = IsotropicElastic {
        lambda: Constant(2.0),
        mu: Constant(1.0),
    };
    let u = space.sample::<2>(|x| [x[0] * x[1], x[1].sin()]);
    let mut expected = vec![0.0; u.len()];
    space.mlt_dg::<2>(&k, &u, &mut expected, 1.0);
    space.sum_shared::<2>(&mut expected);
    let mut out = vec![f64::NAN; u.len()];
    space.mlt_assembled::<2>(&k, &u, &mut out);
    assert_eq!(out, expected);

    let diag: Vec<f64> = (0..space.num_dg_dofs()).map(|i| 1.0 + i as f64).collect();
    let mut v = u.clone();
    space.scale_by::<2>(&diag, &mut v);
    let nloc = Space::<2, Iso2<4>>::NLOC;
    for (i, (a, b)) in v.iter().zip(&u).enumerate() {
        let (e, node) = (i / (2 * nloc), i % nloc);
        assert_eq!(*a, b * diag[e * nloc + node]);
    }
}

/// `axpby_diag` is the inverse mass then the linear combination, bit for bit,
/// on a 2-component vector (the diagonal shared by the components), with and
/// without the fourth term; with `b = 0` it never reads `out`. The leapfrog
/// form gives exactly the update the examples write by hand.
#[test]
fn axpby_diag_fuses_the_inverse_mass() {
    let mesh = square(3, 2, true, Some(bending_2d()));
    let space = Space::<2, Iso2<4>>::new(&mesh, Numbering::Continuous);
    let inv_m = space.inverse_mass(&Constant(2.0));
    let diag = inv_m.diagonal().unwrap();
    let x = space.sample::<2>(|p| [p[0] * p[1], p[1].sin()]);
    let y = space.sample::<2>(|p| [p[0].cos(), p[0] + p[1]]);
    let z = space.sample::<2>(|p| [p[0] - p[1], (2.0 * p[1]).cos()]);
    let out0 = space.sample::<2>(|p| [p[1], p[0] * p[0]]);
    let (a, b, c, d) = (2.0, -1.0, -1e-3, 0.25);
    let mut my = y.clone();
    inv_m.apply::<2>(&mut my);
    let n = x.len();

    let zs: [Option<(f64, &[f64])>; 2] = [None, Some((d, &z))];
    let cases = [(b, zs[0]), (0.0, zs[0]), (b, zs[1]), (0.0, zs[1])];
    for (bb, zz) in cases {
        let expected: Vec<f64> = (0..n)
            .map(|i| {
                let v = if bb == 0.0 { a * x[i] + c * my[i] } else { a * x[i] + bb * out0[i] + c * my[i] };
                match zz {
                    Some((d, z)) => v + d * z[i],
                    None => v,
                }
            })
            .collect();
        let mut out = if bb == 0.0 { vec![f64::NAN; n] } else { out0.clone() };
        space.axpby_diag::<2>(a, &x, bb, &mut out, c, diag, &y, zz);
        assert_eq!(out, expected, "b = {bb}, z: {}", zz.is_some());
    }

    // The examples' leapfrog update with a source, written by hand.
    let (dt, g) = (1e-3, 0.7);
    let mut hand = out0.clone();
    hand.iter_mut()
        .zip(&x)
        .zip(&my)
        .zip(&z)
        .for_each(|(((p, &u), &a), &s)| *p = 2.0 * u - *p - dt * dt * a + dt * dt * g * s);
    let mut fused = out0.clone();
    space.axpby_diag::<2>(2.0, &x, -1.0, &mut fused, -dt * dt, diag, &y, Some((dt * dt * g, &z)));
    assert_eq!(fused, hand);
}

/// `λ_max(M⁻¹K)` by the toolbox's power iteration from sem's parts: the
/// assembled operator, the inverse lumped mass, the mass product and the
/// start vector (what the examples write).
fn lambda_max<const D: usize, const C: usize, S: Shape<D>>(
    space: &Space<D, S>,
    k: &impl PointKernel<D, C>,
    mass: &impl Field<f64>,
    max_iter: usize,
    tol: f64,
) -> lal::EigenEstimate {
    let m_dg = space.mass_dg(mass);
    let inv = space.inverse_mass(mass);
    lal::power_iteration(
        |y| inv.apply::<C>(y),
        |x, y| space.mlt_assembled::<C>(k, x, y),
        |a, b| space.mass_inner::<C>(&m_dg, a, b),
        space.start_vector::<C>(),
        tol,
        max_iter,
    )
}

#[test]
fn power_iteration_matches_dense() {
    // Acoustics, two materials, curved Q2.
    let mesh = square(2, 2, true, Some(bending_2d()));
    let mut mesh = mesh;
    let nodes = mesh.get_nodes().to_vec();
    mesh.set_labels(|_, el| if nodes[el.indexes[0]][0] < 1.0 { 1 } else { 2 });
    let space = Space::<2, Iso2<4>>::new(&mesh, Numbering::Continuous);
    let rho = PerLabel::from_pairs(&[(1, 1.0), (2, 3.0)]);
    let k = AcousticStiffness { rho };
    let mass = Constant(0.5);
    let exact = dense_lambda_max(&space, &k, &space.mass_dg(&mass));
    let est = lambda_max::<2, 1, _>(&space, &k, &mass, 20_000, 1e-14);
    assert!(
        est.lambda <= exact * (1.0 + 1e-12),
        "{} > {exact}",
        est.lambda
    );
    assert!(
        (est.lambda - exact).abs() < 1e-8 * exact,
        "{} vs {exact}",
        est.lambda
    );

    // Elasticity, C = 2.
    let space = Space::<2, Iso2<3>>::new(
        &square(2, 1, false, Some(bilinear_2d())),
        Numbering::Continuous,
    );
    let k = IsotropicElastic {
        lambda: Constant(2.0),
        mu: Constant(1.0),
    };
    let mass = Constant(1.5);
    let exact = dense_lambda_max(&space, &k, &space.mass_dg(&mass));
    let est = lambda_max::<2, 2, _>(&space, &k, &mass, 20_000, 1e-14);
    assert!(
        (est.lambda - exact).abs() < 1e-8 * exact,
        "{} vs {exact}",
        est.lambda
    );
}

#[test]
fn vtk_writer_counts() {
    let dir = std::env::temp_dir().join(format!("lobattox-vtk-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    let space = Space::<2, Iso2<3>>::new(&square(2, 1, false, None), Numbering::Continuous);
    let u = space.sample::<1>(|x| [x[0]]);
    let v = space.sample::<2>(|x| [x[0], x[1]]);
    let w = space.sample::<3>(|_| [1.0, 2.0, 3.0]);
    let path = dir.join("square.vtk");
    VtkWriter::new(&space)
        .write(
            &path,
            &[
                VtkField {
                    name: "p",
                    components: 1,
                    data: &u,
                },
                VtkField {
                    name: "u",
                    components: 2,
                    data: &v,
                },
                VtkField {
                    name: "w",
                    components: 3,
                    data: &w,
                },
            ],
        )
        .unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    // 2 elements × 9 points, 2 × 4 sub-quads.
    assert!(text.contains("POINTS 18 double"));
    assert!(text.contains("CELLS 8 40"));
    assert!(text.contains("CELL_TYPES 8"));
    assert!(text.contains("SCALARS p double 1"));
    assert!(text.contains("VECTORS u double"));
    assert!(text.contains("SCALARS w_2 double 1"));
    assert_eq!(text.lines().filter(|l| *l == "9").count(), 8);

    let space = Space::<3, Iso3<3>>::new(&cube([1, 1, 1], false, None), Numbering::Continuous);
    let path = dir.join("cube.vtk");
    let u = space.sample::<3>(|x| x);
    VtkWriter::new(&space)
        .write(
            &path,
            &[VtkField {
                name: "u",
                components: 3,
                data: &u,
            }],
        )
        .unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.contains("POINTS 27 double"));
    assert!(text.contains("CELLS 8 72"));
    assert!(text.contains("8 0 1 4 3 9 10 13 12"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The article's operator `M⁻¹(R + λ Bᵀ (M^P)⁻¹ B)` (displacement Q3, pressure
/// Q1 with a 2-point Gauss–Legendre mass, `b_h` on the displacement GLL
/// rule, λ = 1e3) through the closure power iteration, against a dense solve.
#[test]
fn power_iteration_on_a_composite_operator() {
    use ondomathx_sem::kernels::{Divergence, DivergenceTranspose};
    use ondomathx_sem::{GeoStorage, Gl, Gll, Quad2};
    use ondomathx_toolbox::lal::power_iteration;
    type DispRule = Quad2<Gll<4>, Gll<4>>;
    type PresMass = Quad2<Gl<2>, Gl<2>>;
    let mesh = square(2, 2, true, Some(bending_2d()));
    let su = Space::<2, Iso2<4>>::builder(&mesh)
        .numbering(Numbering::Continuous)
        .quadrature::<DispRule>(GeoStorage::Store)
        .build();
    let sp = Space::<2, Iso2<2>>::builder(&mesh)
        .quadrature::<PresMass>(GeoStorage::Store)
        .build();
    let lambda = 1e3;
    let r = IsotropicElastic {
        lambda: Constant(0.0),
        mu: Constant(1.0),
    };
    let rho = Constant(1.3);
    let inv_mp = sp.inverse_mass_with_dg::<PresMass>(&Constant(1.0));
    let div = Divergence {
        coef: Constant(1.0),
    };
    let div_t = DivergenceTranspose {
        coef: Constant(1.0),
    };
    // Element-local A x = R x + λ Bᵀ (M^P)⁻¹ B x.
    let local = |x: &[f64], y: &mut [f64]| {
        su.mlt_dg::<2>(&r, x, y, 1.0);
        let mut p = vec![0.0; sp.num_dg_dofs()];
        su.mlt_mixed_dg::<DispRule, 2, 1, _>(&sp, &div, x, &mut p, 1.0);
        inv_mp.apply::<1>(&mut p);
        sp.mlt_add_mixed_dg::<DispRule, 1, 2, _>(&su, &div_t, &p, y, lambda);
    };
    let m = su.mass_dg(&rho);
    let inv_m = su.inverse_mass(&rho);
    let exact = dense_lambda_max_of::<2, _, 2>(&su, local, &m);
    let est = power_iteration(
        |y| inv_m.apply::<2>(y),
        |x, y| {
            local(x, y);
            su.sum_shared::<2>(y);
        },
        |a, b| su.mass_inner::<2>(&m, a, b),
        su.start_vector::<2>(),
        1e-14,
        50_000,
    );
    assert!(
        est.lambda <= exact * (1.0 + 1e-12),
        "{} > {exact}",
        est.lambda
    );
    assert!(
        (est.lambda - exact).abs() < 1e-8 * exact,
        "{} vs {exact} ({} iterations)",
        est.lambda,
        est.n_iter
    );
    // λ dominates: the spectrum is far above the elastic one.
    let elastic = lambda_max::<2, 2, _>(&su, &r, &rho, 50_000, 1e-12).lambda;
    assert!(exact > 10.0 * elastic, "{exact} vs elastic {elastic}");
}
