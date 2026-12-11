//! Facet spaces (`Space::facet_space`, stage A): geometry, numbering, trace,
//! masses and loads on parts of the boundary.

mod common;

use std::f64::consts::PI;

use common::*;
use ondomathx_mesh::mesh::circle::Circle;
use ondomathx_mesh::mesh::square::Square;
use ondomathx_mesh::mesh::Mesh;
use ondomathx_sem::{FacetSpace, Gll2, Iso2, Iso3, Numbering, Shape, Space};
use ondomathx_toolbox::field::Constant;

fn area<const D: usize, S: Shape<D>>(gamma: &FacetSpace<D, S>) -> f64 {
    (0..gamma.num_dg_dofs()).map(|k| gamma.weight_ds(k)).sum()
}

fn total(v: &[f64]) -> f64 {
    v.iter().sum()
}

/// The six faces of a box, by label: areas, outward normals, the whole
/// boundary's numbering.
#[test]
fn box_faces_by_label() {
    // [0, 1] × [0, 2] × [0, 1.5].
    let mesh = cube([2, 3, 2], false, None);
    let space = Space::<3, Iso3<4>>::new(&mesh, Numbering::Continuous);
    let normals = [
        [0.0, 0.0, -1.0],
        [0.0, -1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let areas = [2.0, 1.5, 3.0, 3.0, 1.5, 2.0];
    for label in 0..6 {
        let faces = mesh.select_elements_with_label(2, |_, l| l == label);
        let (gamma, _) = space.facet_space(&mesh, &faces);
        assert!((area(&gamma) - areas[label]).abs() < 1e-12, "label {label}");
        for k in 0..gamma.num_dg_dofs() {
            let n = gamma.normal(k);
            assert!(
                (0..3).all(|c| (n[c] - normals[label][c]).abs() < 1e-12),
                "label {label}: {n:?}"
            );
        }
        assert!((0..gamma.num_elements()).all(|f| gamma.get_label(f) == label));
    }
    let (gamma, link) = space.facet_space(&mesh, &mesh.get_elements_by_dimension(2));
    assert!((area(&gamma) - 13.0).abs() < 1e-12);
    // Boundary nodes of the 7 × 10 × 7 grid of an order-3 space.
    assert_eq!(gamma.num_dofs(), 7 * 10 * 7 - 5 * 8 * 5);
    assert_eq!(gamma.num_loc_dofs(), 16);
    // Every copy of a facet DoF is at the same point, and that point is the
    // domain DoF's.
    let map = gamma.continuous_map().unwrap();
    let mut first = vec![None; gamma.num_dofs()];
    for k in 0..gamma.num_dg_dofs() {
        let g = map.dg2glob(k);
        let x = gamma.xyz(k);
        match first[g] {
            None => first[g] = Some(x),
            Some(y) => assert_eq!(x, y),
        }
        assert_eq!(
            link.parent_dof(g),
            space.continuous_map().unwrap().dg2glob(link.parent_copy(k))
        );
    }
}

/// The trace of a sampled function is the function sampled on the facets.
#[test]
fn trace_of_a_sampled_function() {
    let mesh = cube([2, 2, 3], true, Some(bending_3d()));
    let space = Space::<3, Iso3<5>>::new(&mesh, Numbering::Continuous);
    let (gamma, link) = space.facet_space(&mesh, &mesh.get_elements_by_dimension(2));
    let f = |x: [f64; 3]| [x[0] * x[1] - x[2], (2.0 * x[1]).cos()];
    let u = space.sample::<2>(f);
    let mut t = vec![0.0; 2 * gamma.num_dg_dofs()];
    link.restrict::<2>(&u, &mut t);
    assert_eq!(t, gamma.sample::<2>(f));
}

/// `∮ n ds = 0` and the divergence theorem `∫ div F = ∮ F·n` on a box and
/// on curved Q2 elements: with N = 6 (exact up to degree 9 per direction)
/// both sides are integrated exactly, so they agree to rounding.
#[test]
fn divergence_theorem() {
    let field = |x: [f64; 3]| [x[0] * x[0], x[1] * x[2], x[0] * x[2]];
    let div = |x: [f64; 3]| [2.0 * x[0] + x[2] + x[0]];
    let tol = 1e-13;
    for deformation in [None, Some(bending_3d())] {
        let mesh = cube([2, 3, 2], false, None);
        let mesh = match deformation {
            None => mesh,
            Some(d) => cube([2, 3, 2], true, Some(d)),
        };
        let space = Space::<3, Iso3<6>>::new(&mesh, Numbering::None);
        let (gamma, _) = space.facet_space(&mesh, &mesh.get_elements_by_dimension(2));
        let n_ds = gamma.load_normal_dg::<3>(|_, n| n);
        let nloc = gamma.num_loc_dofs();
        for c in 0..3 {
            let s: f64 = n_ds
                .chunks_exact(3 * nloc)
                .map(|b| b[c * nloc..(c + 1) * nloc].iter().sum::<f64>())
                .sum();
            assert!(s.abs() < tol, "∮ n_{c} ds = {s}");
        }
        let volume = total(&space.load_dg::<1>(div));
        let flux = total(&gamma.load_normal_dg::<1>(|x, n| {
            let f = field(x);
            [f[0] * n[0] + f[1] * n[1] + f[2] * n[2]]
        }));
        assert!(
            (volume - flux).abs() < tol * volume.abs(),
            "{volume} vs {flux}"
        );
    }
}

/// 2D: the perimeter of the square by label, and of the disc (curved
/// boundary from the circle map): length, unit radius, normal = x.
#[test]
fn perimeters_in_2d() {
    let sq = Square::new([0.0, 0.0], 2.0, 1.0, 4, 3, None, None);
    let space = Space::<2, Iso2<4>>::new(&sq, Numbering::Continuous);
    for (label, length) in [(0, 2.0), (1, 1.0), (2, 2.0), (3, 1.0)] {
        let edges = sq.select_elements_with_label(1, |_, l| l == label);
        let (gamma, _) = space.facet_space(&sq, &edges);
        assert!((area(&gamma) - length).abs() < 1e-12, "label {label}");
    }
    let (gamma, _) = space.facet_space(&sq, &sq.get_elements_by_dimension(1));
    // (4·3 + 1)(3·3 + 1) − (4·3 − 1)(3·3 − 1) boundary nodes.
    assert_eq!(gamma.num_dofs(), 13 * 10 - 11 * 8);

    let disc = Circle::new([0.0, 0.0], 1.0, 6, None, None);
    let space = Space::<2, Iso2<7>>::new(&disc, Numbering::Continuous);
    let (gamma, _) = space.facet_space(&disc, &disc.get_elements_by_dimension(1));
    assert!((area(&gamma) - 2.0 * PI).abs() < 1e-8, "{}", area(&gamma));
    for k in 0..gamma.num_dg_dofs() {
        let (x, n) = (gamma.xyz(k), gamma.normal(k));
        assert!((x[0].hypot(x[1]) - 1.0).abs() < 1e-12);
        assert!(
            (n[0] - x[0]).abs() < 1e-12 && (n[1] - x[1]).abs() < 1e-12,
            "{x:?} {n:?}"
        );
    }
    // Upper half of the circle, by barycenter.
    let upper = disc.select_elements(1, |x| x[1] > 0.0);
    let (half, _) = space.facet_space(&disc, &upper);
    assert!((area(&half) - PI).abs() < 1e-8);
}

/// A Robin term in the volume, `extend_add(m · trace(u))`, has the energy
/// `∮ β u²`.
#[test]
fn robin_energy() {
    let mesh = cube([2, 3, 2], false, None);
    let space = Space::<3, Iso3<4>>::new(&mesh, Numbering::Continuous);
    let (gamma, link) = space.facet_space(&mesh, &mesh.get_elements_by_dimension(2));
    let u = space.sample::<1>(|x| [x[0]]);
    let m = gamma.mass_dg(&Constant(2.0));
    let mut t = vec![0.0; gamma.num_dg_dofs()];
    link.restrict::<1>(&u, &mut t);
    let mut r = vec![0.0; t.len()];
    gamma.mlt_add_mass_dg::<1>(&m, &t, &mut r, 1.0);
    let mut v = vec![0.0; u.len()];
    link.extend_add::<1>(&r, &mut v);
    let energy: f64 = v.iter().zip(&u).map(|(a, b)| a * b).sum();
    // ∮ x²: 3 on x = 1, 0 on x = 0, 2/3 on z = 0 and z = 1.5, 1/2 on y = 0
    // and y = 2.
    let exact = 2.0 * (3.0 + 2.0 * 2.0 / 3.0 + 2.0 * 0.5);
    assert!((energy - exact).abs() < 1e-12, "{energy} vs {exact}");
    let load = total(&gamma.load_dg::<1>(|x| [2.0 * x[0] * x[0]]));
    assert!((load - exact).abs() < 1e-12);
}

#[test]
fn without_numbering() {
    let sq = Square::new([0.0, 0.0], 2.0, 1.0, 2, 2, None, None);
    let space = Space::<2, Iso2<3>>::new(&sq, Numbering::None);
    let (gamma, link) = space.facet_space(&sq, &sq.get_elements_by_dimension(1));
    assert!(!gamma.has_numbering() && !link.has_numbering());
    assert_eq!(gamma.num_dg_dofs(), 8 * 3);
}

#[test]
#[should_panic(expected = "isotropic shape")]
fn an_anisotropic_shape_panics() {
    let sq = Square::new([0.0, 0.0], 2.0, 1.0, 2, 2, None, None);
    let space = Space::<2, Gll2<3, 4>>::new(&sq, Numbering::Continuous);
    space.facet_space(&sq, &sq.get_elements_by_dimension(1));
}

#[test]
#[should_panic(expected = "is not of dimension")]
fn a_volume_element_panics() {
    let sq = Square::new([0.0, 0.0], 2.0, 1.0, 2, 2, None, None);
    let space = Space::<2, Iso2<3>>::new(&sq, Numbering::Continuous);
    space.facet_space(&sq, &sq.get_elements_by_dimension(2)[..1]);
}
