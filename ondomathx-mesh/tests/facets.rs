extern crate ondomathx_mesh;

//Facets (entities of dimension d − 1), boundary completion and selection by
//an indicator: ReferenceElement::{get_nfacets, facet_vertexes, facet_normal,
//facet_frame, centroid},
//UnstructuredMesh::{get_facet_sides, get_interface_facets,
//with_boundary_facets} and Mesh::{select_elements,
//select_elements_with_label}.
#[cfg(test)]
mod tests {
    use ondomathx_mesh::mesh::circle::Circle;
    use ondomathx_mesh::mesh::cube::Cube;
    use ondomathx_mesh::mesh::square::Square;
    use ondomathx_mesh::mesh::*;

    const TOL: f64 = 1e-12;

    fn dist(a: &[f64; 3], b: &[f64; 3]) -> f64 {
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
    }

    fn sub(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    }

    fn dot(a: &[f64; 3], b: &[f64; 3]) -> f64 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    fn cross(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    }

    fn mean(points: &[[f64; 3]]) -> [f64; 3] {
        let n = points.len() as f64;
        let mut c = [0.0; 3];
        for p in points {
            for a in 0..3 {
                c[a] += p[a] / n;
            }
        }
        c
    }

    fn def<M: Mesh>(mesh: &M, el: usize, uvw: &[f64; 3]) -> [f64; 3] {
        let mut x = [0.0; 3];
        mesh.get_element_def(el, uvw, &mut x);
        x
    }

    //Normal of an element of dimension d − 1 from its own map, at uvw: the
    //cross product of the tangents in 3D, the tangent turned clockwise in 2D.
    fn own_normal<M: Mesh>(mesh: &M, el: usize, uvw: &[f64; 3]) -> [f64; 3] {
        let mut g = [0.0; 6];
        mesh.get_element_grad_def(el, uvw, &mut g);
        if mesh.get_geometric_dimension() == 3 {
            cross(&[g[0], g[2], g[4]], &[g[1], g[3], g[5]])
        } else {
            [g[1], -g[0], 0.0]
        }
    }

    //Reference position of every node of a geometric element: a vertex, an
    //edge midpoint, a face centroid or the centroid (Lagrange property).
    fn reference_nodes(geo: &GeometricElement) -> Vec<[f64; 3]> {
        let r = geo.reference_element;
        let mut candidates: Vec<[f64; 3]> = r.vertexes.to_vec();
        for e in r.edges {
            candidates.push(mean(&[r.vertexes[e[0]], r.vertexes[e[1]]]));
        }
        for f in r.faces {
            let mut v = f.to_vec();
            v.dedup();
            candidates.push(mean(&v.iter().map(|&i| r.vertexes[i]).collect::<Vec<_>>()));
        }
        candidates.push(r.centroid());
        (0..geo.nshape_functions)
            .map(|k| {
                *candidates
                    .iter()
                    .find(|p| ((geo.shape_functions[k])(&p[..]) - 1.0).abs() < TOL)
                    .unwrap()
            })
            .collect()
    }

    //One curved element of type `geo`: its reference nodes through a smooth
    //nonlinear map (z stays 0 in 2D).
    fn single_element_mesh(geo: &'static GeometricElement) -> UnstructuredMesh {
        let nodes: Vec<[f64; 3]> = reference_nodes(geo)
            .iter()
            .map(|p| {
                [
                    p[0] + 0.1 * p[1] * p[1],
                    p[1] + 0.1 * p[0] * p[0] + 0.05 * p[2],
                    p[2] * (1.0 + 0.1 * p[0]),
                ]
            })
            .collect();
        let element = MeshElement {
            geometric_element: geo,
            label: 3,
            indexes: (0..geo.nshape_functions).collect(),
        };
        UnstructuredMesh::new_from_points_and_elements(nodes, vec![element], None)
    }

    //The same mesh without its elements of dimension d − 1.
    fn volume_only(mesh: &UnstructuredMesh) -> UnstructuredMesh {
        let dim = mesh.get_topologic_dimension();
        let nodes: Vec<[f64; 3]> = (0..mesh.get_nnodes()).map(|i| mesh.get_node(i)).collect();
        let elements = mesh
            .get_elements_by_dimension(dim)
            .into_iter()
            .map(|el| mesh.get_element(el))
            .collect();
        UnstructuredMesh::new_from_points_and_elements(nodes, elements, None)
    }

    //Every element of dimension d − 1 of `mesh` points outward from its
    //volume element.
    fn check_outward(mesh: &UnstructuredMesh, facets: &[usize]) {
        for &b in facets {
            let side = mesh.get_parent_facet(b);
            let fc = mesh
                .get_element(b)
                .geometric_element
                .reference_element
                .centroid();
            let vc = mesh
                .get_element(side.element)
                .geometric_element
                .reference_element
                .centroid();
            let out = sub(&def(mesh, b, &fc), &def(mesh, side.element, &vc));
            assert!(
                dot(&own_normal(mesh, b, &fc), &out) > 0.0,
                "facet element {b} points inward"
            );
        }
    }

    const ALL_2D_3D: [&ReferenceElement; 4] = [&TRIANGLE, &QUADRANGLE, &TETRAHEDRON, &HEXAHEDRON];

    #[test]
    fn reference_facets_frames_and_normals() {
        for r in ALL_2D_3D {
            let dim = r.get_dim();
            let nf = if dim == 2 {
                r.get_nedges()
            } else {
                r.get_nfaces()
            };
            assert_eq!(r.get_nfacets(), nf);
            let c = r.centroid();
            assert!(r.is_inside(&c));
            for f in 0..nf {
                let v = r.facet_vertexes(f);
                let vertexes: Vec<[f64; 3]> = v.iter().map(|&i| r.vertexes[i]).collect();
                //Unit, outward
                let n = r.facet_normal(f);
                assert!((dot(&n, &n) - 1.0).abs() < TOL);
                assert!(
                    dot(&n, &sub(&mean(&vertexes), &c)) > 0.0,
                    "facet {f} of dimension {dim}"
                );
                //The frame maps the facet's reference vertices onto its vertices
                let (o, d1, d2) = r.facet_frame(f);
                let image = |s: f64, t: f64| {
                    [
                        o[0] + s * d1[0] + t * d2[0],
                        o[1] + s * d1[1] + t * d2[1],
                        o[2] + s * d1[2] + t * d2[2],
                    ]
                };
                let facet_reference: &ReferenceElement = match v.len() {
                    2 => &EDGE,
                    3 => &TRIANGLE,
                    _ => &QUADRANGLE,
                };
                for (k, p) in facet_reference.vertexes.iter().enumerate() {
                    assert!(dist(&image(p[0], p[1]), &vertexes[k]) < TOL);
                }
                //and lies on the facet, normal to n
                let p = image(0.3, if dim == 3 { 0.2 } else { 0.0 });
                assert!(dot(&sub(&p, &o), &n).abs() < TOL);
                if dim == 2 {
                    assert!(r.is_on_edge(&p, f));
                } else {
                    assert!(r.is_on_face(&p, f));
                }
            }
        }
    }

    #[test]
    fn interface_facets_between_two_labels() {
        //Cube 4×3×2 cut at x = 0.5: 3·2 interface faces
        let mut mesh =
            Cube::new([0.0; 3], 1.0, 1.0, 1.0, 4, 3, 2, None, None).get_unstructured_mesh();
        let left = mesh.select_elements(3, |x| x[0] < 0.5);
        assert_eq!(left.len(), 2 * 3 * 2);
        mesh.set_labels(|el, e| {
            if e.geometric_element.reference_element.get_dim() < 3 {
                e.label
            } else if left.contains(&el) {
                1
            } else {
                2
            }
        });
        let interface = mesh.get_interface_facets(1, 2);
        assert_eq!(interface.len(), 3 * 2);
        for [s0, s1] in &interface {
            assert_eq!(mesh.get_element(s0.element).label, 1);
            assert_eq!(mesh.get_element(s1.element).label, 2);
            let x = def(&mesh, s0.element, &[0.5; 3]);
            assert!(x[0] < 0.5);
        }
        let swapped: Vec<[FacetSide; 2]> = mesh.get_interface_facets(2, 1);
        assert_eq!(swapped.len(), interface.len());
        for (a, b) in interface.iter().zip(&swapped) {
            assert_eq!(a[0], b[1]);
            assert_eq!(a[1], b[0]);
        }
        assert!(mesh.get_interface_facets(1, 3).is_empty());
    }

    #[test]
    fn completed_facets_are_traces_of_their_volume_element() {
        let types: [&'static GeometricElement; 8] = [
            &TRIANGLE3,
            &TRIANGLE6,
            &QUADRANGLE4,
            &QUADRANGLE9,
            &TETRAHEDRON4,
            &TETRAHEDRON10,
            &HEXAHEDRON8,
            &HEXAHEDRON27,
        ];
        for geo in types {
            let mesh = single_element_mesh(geo);
            let dim = mesh.get_topologic_dimension();
            let completed = mesh.with_boundary_facets(|_, l| 10 + l);
            let nf = geo.reference_element.get_nfacets();
            let facets = completed.get_elements_by_dimension(dim - 1);
            assert_eq!(facets.len(), nf);
            assert_eq!(completed.get_nelements(), 1 + nf);
            let volume = completed.get_element(0);
            let vr = geo.reference_element;
            let mut locals = vec![];
            for &b in &facets {
                let facet = completed.get_element(b);
                assert_eq!(facet.label, 13);
                let side = completed.get_parent_facet(b);
                assert_eq!(side.element, 0);
                locals.push(side.local);
                //The facet's vertices are volume vertices: the facet's frame in
                //the volume reference element, from them.
                let fr = facet.geometric_element.reference_element;
                let w: Vec<usize> = (0..fr.get_nvertexes())
                    .map(|k| {
                        volume
                            .indexes
                            .iter()
                            .position(|&i| i == facet.indexes[k])
                            .unwrap()
                    })
                    .collect();
                assert!(w.iter().all(|&j| j < vr.get_nvertexes()));
                let o = vr.vertexes[w[0]];
                let d1 = sub(&vr.vertexes[w[1]], &o);
                let d2 = if dim == 3 {
                    sub(&vr.vertexes[w[w.len() - 1]], &o)
                } else {
                    [0.0; 3]
                };
                //Same map at points that are not nodes (checks the Q2/P2 node order)
                let samples: [[f64; 3]; 3] = if dim == 2 {
                    [[0.13, 0.0, 0.0], [0.5, 0.0, 0.0], [0.77, 0.0, 0.0]]
                } else {
                    [[0.2, 0.3, 0.0], [0.1, 0.7, 0.0], [0.6, 0.15, 0.0]]
                };
                for p in samples {
                    let uvw = [
                        o[0] + p[0] * d1[0] + p[1] * d2[0],
                        o[1] + p[0] * d1[1] + p[1] * d2[1],
                        o[2] + p[0] * d1[2] + p[1] * d2[2],
                    ];
                    let (xb, xv) = (def(&completed, b, &p), def(&completed, 0, &uvw));
                    assert!(dist(&xb, &xv) < TOL, "msh id {}, facet {b}", geo.msh_id);
                }
            }
            locals.sort();
            assert_eq!(locals, (0..nf).collect::<Vec<_>>());
            check_outward(&completed, &facets);
            //Nothing left to add
            assert_eq!(
                completed.with_boundary_facets(|_, _| 0).get_nelements(),
                completed.get_nelements()
            );
        }
    }

    #[test]
    fn completion_restores_the_cube_boundary() {
        for q2 in [None, Some(true)] {
            let (lx, ly, lz) = (1.0, 2.0, 1.0);
            let full = Cube::new([0.0; 3], lx, ly, lz, 2, 3, 2, None, q2).get_unstructured_mesh();
            let bare = volume_only(&full);
            let completed = bare.with_boundary_facets(|_, _| 7);
            let facets = completed.get_elements_by_dimension(2);
            assert_eq!(facets.len(), 2 * (2 * 3 + 2 * 2 + 3 * 2));
            assert!(facets.iter().all(|&b| completed.get_element(b).label == 7));
            //Same node sets as the Cube's own boundary elements
            let node_sets = |mesh: &UnstructuredMesh| {
                let mut sets: Vec<Vec<usize>> = mesh
                    .get_elements_by_dimension(2)
                    .into_iter()
                    .map(|b| {
                        let mut s = mesh.get_element(b).indexes;
                        s.sort();
                        s
                    })
                    .collect();
                sets.sort();
                sets
            };
            assert_eq!(node_sets(&completed), node_sets(&full));
            //Total area (flat parallelogram faces: |t1 × t2| at the centroid)
            let area: f64 = facets
                .iter()
                .map(|&b| {
                    let n = own_normal(&completed, b, &[0.5, 0.5, 0.0]);
                    dot(&n, &n).sqrt()
                })
                .sum();
            assert!((area - 2.0 * (lx * ly + lx * lz + ly * lz)).abs() < 1e-12);
            check_outward(&completed, &facets);
            //The parametric boundary has the same orientation convention
            check_outward(&full, &full.get_elements_by_dimension(2));
        }
    }

    #[test]
    fn completion_of_the_square_keeps_its_orientation_convention() {
        let full =
            Square::new([0.0, 0.0], 2.0, 1.0, 3, 2, None, Some(true)).get_unstructured_mesh();
        let completed = volume_only(&full).with_boundary_facets(|_, _| 0);
        let facets = completed.get_elements_by_dimension(1);
        assert_eq!(facets.len(), 2 * (3 + 2));
        check_outward(&completed, &facets);
        check_outward(&full, &full.get_elements_by_dimension(1));
    }

    //Heart.mesh: 47717 tetrahedra in 4 regions (labels 100, 101, 102, 200),
    //11288 triangles = its 10220 boundary faces (all present) + 1068 faces
    //between regions. (Vizir's 1788 "missing faces" are the 894 faces between
    //regions that have no triangle, counted once per side.)
    #[test]
    fn completion_of_the_heart() {
        let heart = UnstructuredMesh::new_from_mesh("./assets/Heart.mesh").unwrap();
        let n_boundary = heart.get_boundary_facets().len();
        assert_eq!(n_boundary, 10220);
        //Its boundary is complete: nothing to add
        assert_eq!(
            heart.with_boundary_facets(|_, _| 0).get_nelements(),
            heart.get_nelements()
        );

        //Without its triangles: the completion restores the boundary ones
        let bare = volume_only(&heart);
        let completed = bare.with_boundary_facets(|_, l| 1000 + l);
        let added = completed.get_elements_by_dimension(2);
        assert_eq!(added.len(), n_boundary);
        for el in 0..bare.get_nelements() {
            assert_eq!(
                completed.get_element(el).indexes,
                bare.get_element(el).indexes
            );
        }
        //Same node sets as the Heart's boundary triangles; the label is that
        //of the region behind
        let boundary_sets = |mesh: &UnstructuredMesh, elements: &[usize]| {
            let mut sets: Vec<Vec<usize>> = elements
                .iter()
                .filter(|&&b| mesh.get_facet_sides(mesh.get_neighbour_faces(b)[0]).len() == 1)
                .map(|&b| {
                    let mut s = mesh.get_element(b).indexes;
                    s.sort();
                    s
                })
                .collect();
            sets.sort();
            sets
        };
        assert_eq!(
            boundary_sets(&completed, &added),
            boundary_sets(&heart, &heart.get_elements_by_dimension(2))
        );
        for &b in &added {
            let side = completed.get_parent_facet(b);
            assert_eq!(
                completed.get_element(b).label,
                1000 + completed.get_element(side.element).label
            );
        }
        check_outward(&completed, &added);
        //The numbering is unchanged (facet elements bring no DoF)
        let p2 = DoFSet::new(reference_nodes(&TETRAHEDRON10), &TETRAHEDRON);
        assert_eq!(completed.get_numbering(&p2).1, bare.get_numbering(&p2).1);
        //Nothing left to add
        assert_eq!(
            completed.with_boundary_facets(|_, _| 0).get_nelements(),
            completed.get_nelements()
        );
    }

    fn shear_2d() -> Diffeomorphism {
        Diffeomorphism {
            inner_dim: 2,
            outer_dim: 2,
            params: vec![],
            diffeo: |_p, x, f| {
                f[0] = x[0] + 0.3 * x[1] * x[1];
                f[1] = x[1];
            },
            grad_diffeo: |_p, x, g| {
                g[0] = 1.0;
                g[1] = 0.6 * x[1];
                g[2] = 0.0;
                g[3] = 1.0;
            },
            inner_deformation: None,
        }
    }

    fn shear_3d() -> Diffeomorphism {
        Diffeomorphism {
            inner_dim: 3,
            outer_dim: 3,
            params: vec![],
            diffeo: |_p, x, f| {
                f[0] = x[0] + 0.3 * x[2] * x[2];
                f[1] = x[1];
                f[2] = x[2];
            },
            grad_diffeo: |_p, x, g| {
                g.copy_from_slice(&[1.0, 0.0, 0.6 * x[2], 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
            },
            inner_deformation: None,
        }
    }

    #[test]
    fn selection_agrees_with_the_unstructured_view() {
        let indicator = |x: &[f64; 3]| x[0] + 0.4 * x[1] - 0.2 * x[2] < 0.9;
        for deformation in [false, true] {
            for q2 in [None, Some(true)] {
                let square =
                    Square::new([0.0, 0.0], 2.0, 1.0, 5, 4, deformation.then(shear_2d), q2);
                let cube = Cube::new(
                    [0.0; 3],
                    1.0,
                    2.0,
                    1.0,
                    4,
                    3,
                    3,
                    deformation.then(shear_3d),
                    q2,
                );
                for dim in [1, 2] {
                    let a = square.select_elements(dim, indicator);
                    assert!(!a.is_empty());
                    assert_eq!(
                        a,
                        square
                            .get_unstructured_mesh()
                            .select_elements(dim, indicator)
                    );
                }
                for dim in [2, 3] {
                    let a = cube.select_elements(dim, indicator);
                    assert!(!a.is_empty());
                    assert_eq!(
                        a,
                        cube.get_unstructured_mesh().select_elements(dim, indicator)
                    );
                }
            }
        }
    }

    #[test]
    fn selection_by_barycenter_and_label() {
        //Cube 4×4×2: half of the top face (label 5), a quarter of the volume
        let cube = Cube::new([0.0; 3], 1.0, 1.0, 1.0, 4, 4, 2, None, None);
        let top_left = cube.select_elements_with_label(2, |x, l| l == 5 && x[0] < 0.5);
        assert_eq!(top_left.len(), 4 * 4 / 2);
        assert!(top_left.iter().all(|&b| cube.get_element(b).label == 5));
        assert_eq!(
            cube.select_elements(3, |x| x[0] < 0.5 && x[1] < 0.5).len(),
            2 * 2 * 2
        );
        //Labels only: the same as get_elements_by_dimension_and_label
        assert_eq!(
            cube.select_elements_with_label(2, |_, l| l == 3),
            cube.get_elements_by_dimension_and_label(3, 2)
        );
        //Circle: the upper half of its boundary (barycenters on the curved map)
        let circle = Circle::new([0.0, 0.0], 1.0, 8, None, Some(true));
        let boundary = circle.get_elements_by_dimension(1);
        let upper = circle.select_elements(1, |x| x[1] > 0.0);
        assert_eq!(2 * upper.len(), boundary.len());
        for &b in &upper {
            let x = def(&circle, b, &[0.5, 0.0, 0.0]);
            assert!((dot(&x, &x).sqrt() - 1.0).abs() < 1e-12);
        }
    }
}
