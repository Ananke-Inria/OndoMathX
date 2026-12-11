//! Spaces on the facets of a volume space: a part of the boundary, as the
//! traces of the volume elements.
//!
//! The nodes of a facet are the GLL nodes of its volume element on that
//! facet, in the volume's local order, so the trace is a gather
//! (`DgRestriction::restrict`) and the continuous numbering is the volume's,
//! compacted. The geometry (`xyz`, outward unit normal `n`, `w·ds`) is
//! computed once from the volume Jacobian at these nodes (Nanson's formula),
//! so curved and mapped elements have their exact trace. Integrals are GLL
//! collocation on the facet: the surface mass is diagonal.

use std::marker::PhantomData;

use ondomathx_mesh::mesh::Mesh;
use ondomathx_toolbox::field::{At, Field};
use ondomathx_toolbox::numbering::{DgMap, DgRestriction};
use rayon::prelude::*;

use crate::element::shape::Shape;
use crate::geometry::{cofactor, det};
use crate::space::Space;

/// GLL space on facets of a volume [`Space`] (`D − 1`-dimensional elements
/// in dimension `D`), built by [`Space::facet_space`].
///
/// Storage `[facet][comp][node]`, `N^(D−1)` nodes per facet (`N` the GLL
/// count of the volume shape, isotropic), an optional continuous numbering
/// (the volume's, restricted to the facet nodes). The space does not borrow
/// the volume space or the mesh.
pub struct FacetSpace<const D: usize, S: Shape<D>> {
    nloc: usize,
    /// Boundary element (mesh, dimension `D − 1`) of each facet.
    mesh_elem: Vec<usize>,
    /// Volume storage element of each facet.
    parent_elem: Vec<usize>,
    labels: Vec<usize>,
    /// Per facet node (DG index `f·nloc + i`).
    xyz: Vec<[f64; D]>,
    normal: Vec<[f64; D]>,
    weight_ds: Vec<f64>,
    dg_map: Option<DgMap>,
    _shape: PhantomData<S>,
}

impl<const D: usize, S: Shape<D>> Space<D, S> {
    /// The space on the facets carried by the boundary elements `elements`
    /// (mesh elements of dimension `D − 1`, e.g.
    /// `mesh.select_elements_with_label(D − 1, …)`; a mesh whose boundary
    /// elements are incomplete is completed by
    /// `UnstructuredMesh::with_boundary_facets`), with its link to this
    /// space: `restrict` is the trace, `extend_add` its adjoint. The volume
    /// side of each facet is `UnstructuredMesh::get_parent_facet`. `mesh` is
    /// the one this space was built from.
    ///
    /// Panics on an anisotropic shape, on a duplicated element, or if an
    /// element is not of dimension `D − 1` or lies on no element of this
    /// space.
    pub fn facet_space<M: Mesh>(
        &self,
        mesh: &M,
        elements: &[usize],
    ) -> (FacetSpace<D, S>, DgRestriction) {
        let n = S::N[0];
        assert!(
            (0..D).all(|d| S::N[d] == n),
            "facet spaces need an isotropic shape (N = {:?})",
            &S::N[..D]
        );
        let mut sorted = elements.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(
            sorted.len(),
            elements.len(),
            "a boundary element appears twice"
        );

        let vol_nloc = Self::NLOC;
        let nloc = n.pow(D as u32 - 1);
        // Volume local nodes on each reference facet, keyed by
        // (direction d, side 0 at u_d = 0 or 1 at u_d = 1).
        let on_facet: Vec<Vec<usize>> = (0..2 * D)
            .map(|key| {
                let (d, side) = (key / 2, key % 2);
                let at = if side == 0 { 0 } else { n - 1 };
                (0..vol_nloc)
                    .filter(|&i| Self::multi_index(i)[d] == at)
                    .collect()
            })
            .collect();

        let um = mesh.get_unstructured_mesh();
        let mut storage = vec![usize::MAX; um.get_nelements()];
        for (e, &m) in self.mesh_elem.iter().enumerate() {
            storage[m] = e;
        }

        let nf = elements.len();
        let mut fs = FacetSpace {
            nloc,
            mesh_elem: elements.to_vec(),
            parent_elem: Vec::with_capacity(nf),
            labels: Vec::with_capacity(nf),
            xyz: Vec::with_capacity(nf * nloc),
            normal: Vec::with_capacity(nf * nloc),
            weight_ds: Vec::with_capacity(nf * nloc),
            dg_map: None,
            _shape: PhantomData,
        };
        let mut parent = Vec::with_capacity(nf * nloc);
        for &b in elements {
            let side = um.get_parent_facet(b);
            let e = storage[side.element];
            assert!(
                e != usize::MAX,
                "boundary element {b} lies on mesh element {}, not in the space",
                side.element
            );
            // Direction and side of the facet from its reference normal ±e_d.
            let reference = um
                .get_element(side.element)
                .geometric_element
                .reference_element;
            let nref = reference.facet_normal(side.local);
            let d = (0..D)
                .find(|&d| (nref[d].abs() - 1.0).abs() < 1e-12)
                .expect("a facet of a quadrangle or hexahedron");
            let sign = nref[d].signum();
            let key = 2 * d + usize::from(sign > 0.0);
            fs.parent_elem.push(e);
            fs.labels.push(um.get_element(b).label);
            for &i in &on_facet[key] {
                let (x, j) = self.map_and_jacobian(e, i);
                // Nanson: n ds = cof(J) N̂ dŝ, oriented by the sign of det J.
                let a = cofactor(&j).column(d) * sign;
                let ds = a.norm();
                let s = det(&j).signum() / ds;
                let w: f64 = Self::multi_index(i)
                    .iter()
                    .enumerate()
                    .filter(|&(dd, _)| dd != d)
                    .map(|(dd, &k)| self.weights_1d(dd)[k])
                    .product();
                fs.xyz.push(core::array::from_fn(|c| x[c]));
                fs.normal.push(core::array::from_fn(|c| a[c] * s));
                fs.weight_ds.push(w * ds);
                parent.push(e * vol_nloc + i);
            }
        }
        let link = match self.continuous_map() {
            Some(parent_map) => {
                let (map, link) = DgRestriction::compact(&parent, nloc, vol_nloc, parent_map);
                fs.dg_map = Some(map);
                link
            }
            None => DgRestriction::new(&parent, nloc, vol_nloc),
        };
        (fs, link)
    }
}

impl<const D: usize, S: Shape<D>> FacetSpace<D, S> {
    /// Number of facets.
    pub fn num_elements(&self) -> usize {
        self.mesh_elem.len()
    }

    /// Nodes per facet and component, `N^(D−1)`.
    pub fn num_loc_dofs(&self) -> usize {
        self.nloc
    }

    /// Number of facet nodes, `num_elements · nloc` (entries of a
    /// 1-component DG vector).
    pub fn num_dg_dofs(&self) -> usize {
        self.xyz.len()
    }

    /// Whether the space has a continuous numbering (the volume space has).
    pub fn has_numbering(&self) -> bool {
        self.dg_map.is_some()
    }

    /// The continuous numbering (`None` if the volume space has none).
    pub fn continuous_map(&self) -> Option<&DgMap> {
        self.dg_map.as_ref()
    }

    fn dg_map(&self) -> &DgMap {
        self.dg_map
            .as_ref()
            .expect("this function needs the continuous numbering: build the volume space with Numbering::Continuous")
    }

    /// Number of global DoFs (distinct facet nodes).
    pub fn num_dofs(&self) -> usize {
        self.dg_map().num_dofs()
    }

    /// Shared-DoF sum (see [`Space::sum_shared`]).
    pub fn sum_shared<const C: usize>(&self, v: &mut [f64]) {
        self.dg_map().sum_shared::<C>(v);
    }

    /// DG → global: the sum of the copies (see [`Space::collect_dg`]).
    pub fn collect_dg<const C: usize>(&self, dg: &[f64], cg: &mut [f64]) {
        self.dg_map().collect_dg::<C>(dg, cg);
    }

    /// Global → DG: every copy receives the value of its DoF.
    pub fn scatter_cg<const C: usize>(&self, cg: &[f64], dg: &mut [f64]) {
        self.dg_map().scatter_cg::<C>(cg, dg);
    }

    /// Boundary element (mesh, dimension `D − 1`) of facet `f`.
    pub fn mesh_element(&self, f: usize) -> usize {
        self.mesh_elem[f]
    }

    /// Volume storage element of facet `f`.
    pub fn parent_element(&self, f: usize) -> usize {
        self.parent_elem[f]
    }

    /// Label of facet `f` (its boundary element's).
    pub fn get_label(&self, f: usize) -> usize {
        self.labels[f]
    }

    /// Physical coordinates of facet node `k = f·nloc + i`.
    pub fn xyz(&self, k: usize) -> [f64; D] {
        self.xyz[k]
    }

    /// Outward unit normal (out of the volume element) at facet node `k`.
    pub fn normal(&self, k: usize) -> [f64; D] {
        self.normal[k]
    }

    /// GLL weight times area element, `w·ds`, at facet node `k`: the
    /// quadrature weight of the node on the physical facet.
    pub fn weight_ds(&self, k: usize) -> f64 {
        self.weight_ds[k]
    }

    /// Samples `f` at every facet node: a `C`-component DG vector.
    pub fn sample<const C: usize>(&self, f: impl Fn([f64; D]) -> [f64; C] + Sync) -> Vec<f64> {
        self.nodal::<C>(|x, _| f(x), false)
    }

    /// Facet-local lumped mass `c·w·ds`, one value per facet node (before the
    /// shared-DoF sum). The coefficient sees the node's `xyz`, its facet's
    /// label and its DG index.
    pub fn mass_dg(&self, coef: &impl Field<f64>) -> Vec<f64> {
        let nloc = self.nloc;
        let mut m = vec![0.0; self.num_dg_dofs()];
        m.par_chunks_mut(nloc).enumerate().for_each(|(f, block)| {
            for (i, out) in block.iter_mut().enumerate() {
                let k = f * nloc + i;
                let p = At {
                    xyz: &self.xyz[k],
                    label: self.labels[f],
                    index: k,
                };
                *out = coef.eval(&p) * self.weight_ds[k];
            }
        });
        m
    }

    /// Facet-local load `F_i = ∫ f·φ_i ds` (GLL rule): `w_i·ds_i·f(x_i)`, `C`
    /// components, before the shared-DoF sum.
    pub fn load_dg<const C: usize>(&self, f: impl Fn([f64; D]) -> [f64; C] + Sync) -> Vec<f64> {
        self.nodal::<C>(|x, _| f(x), true)
    }

    /// Facet-local load of a function of the point and the outward normal,
    /// `F_i = ∫ f(x, n)·φ_i ds` (e.g. a normal flux `g(x)·n`, a traction
    /// `σ(x)·n`).
    pub fn load_normal_dg<const C: usize>(
        &self,
        f: impl Fn([f64; D], [f64; D]) -> [f64; C] + Sync,
    ) -> Vec<f64> {
        self.nodal::<C>(f, true)
    }

    /// `f(x, n)` at every facet node, times `w·ds` if `weighted`.
    fn nodal<const C: usize>(
        &self,
        f: impl Fn([f64; D], [f64; D]) -> [f64; C] + Sync,
        weighted: bool,
    ) -> Vec<f64> {
        let nloc = self.nloc;
        let mut v = vec![0.0; self.num_dg_dofs() * C];
        v.par_chunks_mut(C * nloc)
            .enumerate()
            .for_each(|(fct, block)| {
                for i in 0..nloc {
                    let k = fct * nloc + i;
                    let w = if weighted { self.weight_ds[k] } else { 1.0 };
                    let val = f(self.xyz[k], self.normal[k]);
                    for c in 0..C {
                        block[c * nloc + i] = w * val[c];
                    }
                }
            });
        v
    }

    /// `v += α·m·u` node by node, `C` components (`m` one value per facet
    /// node, e.g. [`FacetSpace::mass_dg`]). A Robin or absorbing term in
    /// the volume is `extend_add` of this applied to the trace.
    pub fn mlt_add_mass_dg<const C: usize>(&self, m: &[f64], u: &[f64], v: &mut [f64], alpha: f64) {
        let nloc = self.nloc;
        assert_eq!(m.len(), self.num_dg_dofs(), "mass length");
        assert_eq!(u.len(), self.num_dg_dofs() * C, "vector length");
        assert_eq!(v.len(), u.len(), "vector length");
        v.par_chunks_mut(C * nloc)
            .zip(u.par_chunks(C * nloc))
            .enumerate()
            .for_each(|(f, (vb, ub))| {
                let mf = &m[f * nloc..(f + 1) * nloc];
                for (vc, uc) in vb.chunks_exact_mut(nloc).zip(ub.chunks_exact(nloc)) {
                    for i in 0..nloc {
                        vc[i] += alpha * mf[i] * uc[i];
                    }
                }
            });
    }
}
