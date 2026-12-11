//! Subdomains: spaces on part of the elements (`SpaceBuilder::elements`,
//! `Space::subspace`) and their link to the domain space
//! (`Space::restriction_to`, `DgRestriction`).

mod common;

use common::*;
use ondomathx_mesh::mesh::square::Square;
use ondomathx_mesh::mesh::Mesh;
use ondomathx_sem::kernels::AcousticStiffness;
use ondomathx_sem::{GeoStorage, Gl, Iso2, Iso3, Numbering, Quad2, Space};
use ondomathx_toolbox::field::Constant;

fn f2(x: [f64; 2]) -> [f64; 1] {
    [(1.3 * x[0]).sin() + x[0] * x[1] * x[1]]
}

fn f3(x: [f64; 3]) -> [f64; 1] {
    [(1.3 * x[0]).sin() + x[1] * x[2] - 0.4 * x[0] * x[2] * x[2]]
}

/// Selecting every element gives the domain space: same numbering, same
/// operator, the identity link.
#[test]
fn full_selection_is_the_domain_space() {
    // Two geometric groups (affine for y ≤ 1, Q1 above).
    let mesh = cube([2, 3, 2], false, Some(partial_3d()));
    let space = Space::<3, Iso3<4>>::new(&mesh, Numbering::Continuous);
    let all = mesh.get_elements_by_dimension(3);
    let (sub, link) = space.subspace(&mesh, &all);
    assert_eq!(sub.num_dofs(), space.num_dofs());
    assert!((0..space.num_dg_dofs()).all(|k| link.parent_copy(k) == k));
    assert!((0..space.num_dofs()).all(|g| link.parent_dof(g) == g));
    let k = AcousticStiffness { rho: Constant(1.0) };
    let u = space.sample::<1>(f3);
    let (mut v, mut vs) = (vec![0.0; u.len()], vec![0.0; u.len()]);
    space.mlt_dg::<1>(&k, &u, &mut v, 1.0);
    sub.mlt_dg::<1>(&k, &sub.sample::<1>(f3), &mut vs, 1.0);
    assert_eq!(v, vs);
}

/// On a curved (mapped) mesh, the subdomain's operators, loads and samples
/// are the domain's on its elements, bitwise (element-local results).
#[test]
fn subdomain_operators_are_the_domain_ones() {
    let sq = Square::new([0.0, 0.0], 2.0, 1.0, 6, 3, Some(bending_2d()), Some(false));
    type Q = Quad2<Gl<3>, Gl<4>>;
    let space = Space::<2, Iso2<5>>::builder(&sq)
        .numbering(Numbering::Continuous)
        .quadrature::<Q>(GeoStorage::Store)
        .build();
    let sel = sq.select_elements(2, |x| x[0] < 1.0 && x[1] > 0.3);
    assert!(!sel.is_empty() && sel.len() < space.num_elements());
    let sub = Space::<2, Iso2<5>>::builder(&sq)
        .elements(&sel)
        .numbering(Numbering::Continuous)
        .quadrature::<Q>(GeoStorage::Store)
        .build();
    let link = space.restriction_to(&sub);
    assert_eq!(sub.num_elements(), sel.len());

    let restrict = |v: &[f64]| {
        let mut r = vec![0.0; sub.num_dg_dofs()];
        link.restrict::<1>(v, &mut r);
        r
    };
    let u = space.sample::<1>(f2);
    assert_eq!(restrict(&u), sub.sample::<1>(f2));
    let k = AcousticStiffness { rho: Constant(2.0) };
    let mut v = vec![0.0; u.len()];
    space.mlt_dg::<1>(&k, &u, &mut v, 1.0);
    let mut vs = vec![0.0; sub.num_dg_dofs()];
    sub.mlt_dg::<1>(&k, &restrict(&u), &mut vs, 1.0);
    assert_eq!(restrict(&v), vs);
    assert_eq!(
        restrict(&space.load_with_dg::<Q, 1>(f2)),
        sub.load_with_dg::<Q, 1>(f2)
    );
    assert_eq!(
        restrict(&space.mass_dg(&Constant(1.0))),
        sub.mass_dg(&Constant(1.0))
    );

    // Assembled vectors: restricting the assembled domain vector and
    // assembling on the subdomain differ only at the subdomain's boundary;
    // the DoF map sends every subdomain DoF to the domain DoF at its node.
    let mut cg = vec![0.0; space.num_dofs()];
    space.collect_avg_dg::<1>(&u, &mut cg);
    let mut cgs = vec![0.0; sub.num_dofs()];
    link.restrict_cg::<1>(&cg, &mut cgs);
    let mut us = vec![0.0; sub.num_dg_dofs()];
    sub.scatter_cg::<1>(&cgs, &mut us);
    assert_eq!(us, restrict(&u));
}

/// The subdomain numbering: the DoFs of the selected elements only,
/// continuous, and extension after restriction keeps the selected values.
#[test]
fn subdomain_numbering_and_transfers() {
    let sq = Square::new([0.0, 0.0], 2.0, 1.0, 4, 2, None, None);
    let space = Space::<2, Iso2<4>>::new(&sq, Numbering::Continuous);
    let (sub, link) = space.subspace(&sq, &sq.select_elements(2, |x| x[0] < 1.0));
    // 2 × 2 elements of order 3: (2·3 + 1)² DoFs.
    assert_eq!((sub.num_elements(), sub.num_dofs()), (4, 49));
    assert_eq!(link.num_dofs(), Some(49));
    // Every subdomain DoF is the domain DoF at the same point.
    let x = space.sample::<2>(|x| x);
    let mut xs = vec![0.0; 2 * sub.num_dg_dofs()];
    link.restrict::<2>(&x, &mut xs);
    assert_eq!(xs, sub.sample::<2>(|x| x));
    let nloc = sub.num_loc_dofs();
    for e in 0..sub.num_elements() {
        for i in 0..nloc {
            let g = sub.continuous_map().unwrap().dg2glob(e * nloc + i);
            let g_p = space
                .continuous_map()
                .unwrap()
                .dg2glob(link.parent_copy(e * nloc + i));
            assert_eq!(link.parent_dof(g), g_p);
        }
    }
    // extend_add(restrict(u)) = u on the subdomain's copies, 0 elsewhere.
    let u = space.sample::<1>(f2);
    let mut us = vec![0.0; sub.num_dg_dofs()];
    link.restrict::<1>(&u, &mut us);
    let mut back = vec![0.0; u.len()];
    link.extend_add::<1>(&us, &mut back);
    for k in 0..u.len() {
        let inside = (0..sub.num_dg_dofs()).any(|s| link.parent_copy(s) == k);
        assert_eq!(back[k], if inside { u[k] } else { 0.0 });
    }
}

#[test]
fn without_numbering_the_link_has_copies_only() {
    let sq = Square::new([0.0, 0.0], 2.0, 1.0, 4, 2, None, None);
    let space = Space::<2, Iso2<3>>::new(&sq, Numbering::None);
    let (sub, link) = space.subspace(&sq, &sq.select_elements(2, |x| x[1] < 0.5));
    assert!(!sub.has_numbering() && !link.has_numbering());
    assert_eq!(link.num_dg_dofs(), sub.num_dg_dofs());
}

#[test]
#[should_panic(expected = "is not in the domain space")]
fn a_subdomain_outside_the_domain_space_panics() {
    let sq = Square::new([0.0, 0.0], 2.0, 1.0, 4, 2, None, None);
    let left = Space::<2, Iso2<3>>::builder(&sq)
        .elements(&sq.select_elements(2, |x| x[0] < 1.0))
        .build();
    let right = Space::<2, Iso2<3>>::builder(&sq)
        .elements(&sq.select_elements(2, |x| x[0] > 1.0))
        .build();
    left.restriction_to(&right);
}

#[test]
#[should_panic(expected = "is not a volume element")]
fn a_boundary_element_in_the_selection_panics() {
    let sq = Square::new([0.0, 0.0], 2.0, 1.0, 4, 2, None, None);
    let edge = sq.get_elements_by_dimension(1)[0];
    Space::<2, Iso2<3>>::builder(&sq).elements(&[edge]).build();
}
