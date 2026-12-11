//! The map between per-element ("DG") storage and the global DoFs of a
//! continuous space, shared by `ondomathx-tetrix` and `ondomathx-sem`.
//!
//! A DG vector stores every element's nodes contiguously: with `C`
//! components and `nloc` nodes per element, component `c` of local node `i`
//! of element `e` is at `e·C·nloc + c·nloc + i` (`[elem][comp][node]`). A
//! global DoF shared by `k` elements has `k` copies. A global vector stores
//! one value per DoF and component, `g·C + c` (`[dof][comp]`).
//!
//! Copies are always visited in increasing DG index, so every sum has a
//! fixed order (results do not depend on the number of threads).

use rayon::prelude::*;

/// DG ↔ global map of a continuous space: for each global DoF its copies
/// (`glob2dg`, CSR), for each copy its DoF (`dg2glob`), and the DoFs with at
/// least two copies (the shared groups, the only ones a shared-DoF sum
/// touches). Indices are `u32` (at most `u32::MAX` copies).
pub struct DgMap {
    nloc: usize,
    n_dof: usize,
    dg2glob: Vec<u32>,
    glob_offsets: Vec<u32>,
    glob_indices: Vec<u32>,
    shared_offsets: Vec<u32>,
    shared_indices: Vec<u32>,
}

/// A raw pointer that may be shared between the tasks of a parallel loop
/// whose writes are disjoint (see the SAFETY comments).
#[derive(Clone, Copy)]
struct SharedPtr(*mut f64);
unsafe impl Send for SharedPtr {}
unsafe impl Sync for SharedPtr {}

impl SharedPtr {
    /// The pointer (a method, so that closures capture the whole wrapper).
    fn get(self) -> *mut f64 {
        self.0
    }
}

impl DgMap {
    /// From a flat table in storage order: `loc2glob[e·nloc + i]` is the
    /// global DoF of local node `i` of element `e`, in `0..n_dof`. Panics if
    /// a DoF has no copy or if there are more than `u32::MAX` copies.
    pub fn new(loc2glob: &[usize], nloc: usize, n_dof: usize) -> Self {
        assert!(nloc > 0, "nloc must be positive");
        assert!(
            loc2glob.len().is_multiple_of(nloc),
            "table length {} is not a multiple of nloc = {nloc}",
            loc2glob.len()
        );
        let n_dg = loc2glob.len();
        assert!(n_dg <= u32::MAX as usize, "{n_dg} copies exceed u32 indices");
        let mut count = vec![0u32; n_dof];
        for &g in loc2glob {
            assert!(g < n_dof, "DoF {g} out of range 0..{n_dof}");
            count[g] += 1;
        }
        if let Some(g) = count.iter().position(|&c| c == 0) {
            panic!("DoF {g} has no copy");
        }
        let mut glob_offsets = Vec::with_capacity(n_dof + 1);
        glob_offsets.push(0u32);
        for &c in &count {
            glob_offsets.push(glob_offsets.last().unwrap() + c);
        }
        let mut next: Vec<u32> = glob_offsets[..n_dof].to_vec();
        let mut glob_indices = vec![0u32; n_dg];
        for (k, &g) in loc2glob.iter().enumerate() {
            glob_indices[next[g] as usize] = k as u32;
            next[g] += 1;
        }
        let mut shared_offsets = vec![0u32];
        let mut shared_indices = Vec::new();
        for g in 0..n_dof {
            let copies = &glob_indices[glob_offsets[g] as usize..glob_offsets[g + 1] as usize];
            if copies.len() >= 2 {
                shared_indices.extend_from_slice(copies);
                shared_offsets.push(shared_indices.len() as u32);
            }
        }
        DgMap {
            nloc,
            n_dof,
            dg2glob: loc2glob.iter().map(|&g| g as u32).collect(),
            glob_offsets,
            glob_indices,
            shared_offsets,
            shared_indices,
        }
    }

    /// From the result of a mesh numbering (`UnstructuredMesh::get_numbering`
    /// or `Mesh::get_tensor_numbering`: one row of global DoFs per mesh
    /// element, and their count), keeping the mesh elements `elements` in
    /// this order (the space's storage order). Every kept row has the same
    /// length, `nloc`.
    pub fn from_numbering(numbering: &[Vec<usize>], n_dof: usize, elements: &[usize]) -> Self {
        assert!(!elements.is_empty(), "no element");
        let nloc = numbering[elements[0]].len();
        let mut flat = Vec::with_capacity(elements.len() * nloc);
        for &m in elements {
            assert_eq!(numbering[m].len(), nloc, "element {m}: not {nloc} DoFs");
            flat.extend_from_slice(&numbering[m]);
        }
        // DoFs numbered only on elements that are not kept get no copy:
        // renumber the kept ones contiguously.
        let mut new_id = vec![usize::MAX; n_dof];
        let mut n = 0;
        for g in flat.iter_mut() {
            if new_id[*g] == usize::MAX {
                new_id[*g] = n;
                n += 1;
            }
            *g = new_id[*g];
        }
        if n == n_dof {
            // Already contiguous: keep the mesh's numbering.
            let mut flat = Vec::with_capacity(elements.len() * nloc);
            for &m in elements {
                flat.extend_from_slice(&numbering[m]);
            }
            return Self::new(&flat, nloc, n_dof);
        }
        Self::new(&flat, nloc, n)
    }

    /// Nodes per element.
    pub fn num_loc_dofs(&self) -> usize {
        self.nloc
    }

    /// Number of global DoFs.
    pub fn num_dofs(&self) -> usize {
        self.n_dof
    }

    /// Number of copies (DG size of one component), `num_elements · nloc`.
    pub fn num_dg_dofs(&self) -> usize {
        self.dg2glob.len()
    }

    /// Number of elements.
    pub fn num_elements(&self) -> usize {
        self.dg2glob.len() / self.nloc
    }

    /// Global DoF of copy `k` (`k = e·nloc + i`).
    pub fn dg2glob(&self, k: usize) -> usize {
        self.dg2glob[k] as usize
    }

    /// The copies of global DoF `g`, in increasing order.
    pub fn glob2dg(&self, g: usize) -> &[u32] {
        &self.glob_indices[self.glob_offsets[g] as usize..self.glob_offsets[g + 1] as usize]
    }

    /// Number of copies of global DoF `g`.
    pub fn multiplicity(&self, g: usize) -> usize {
        (self.glob_offsets[g + 1] - self.glob_offsets[g]) as usize
    }

    /// Bytes held by the map.
    pub fn memory_bytes(&self) -> usize {
        4 * (self.dg2glob.len()
            + self.glob_offsets.len()
            + self.glob_indices.len()
            + self.shared_offsets.len()
            + self.shared_indices.len())
    }

    /// Position of component `c` of copy `k` in a `C`-component DG vector.
    #[inline]
    fn at<const C: usize>(&self, k: usize, c: usize) -> usize {
        if C == 1 {
            k
        } else {
            (k / self.nloc) * C * self.nloc + c * self.nloc + k % self.nloc
        }
    }

    fn check<const C: usize>(&self, dg: usize, cg: Option<usize>) {
        assert_eq!(dg, self.num_dg_dofs() * C, "DG vector length");
        if let Some(cg) = cg {
            assert_eq!(cg, self.n_dof * C, "global vector length");
        }
    }

    /// `cg[g] = Σ` of the copies of `g` (DG → global, the assembly).
    pub fn collect_dg<const C: usize>(&self, dg: &[f64], cg: &mut [f64]) {
        self.check::<C>(dg.len(), Some(cg.len()));
        cg.par_chunks_mut(C).enumerate().for_each(|(g, out)| {
            for (c, o) in out.iter_mut().enumerate() {
                *o = self.glob2dg(g).iter().map(|&k| dg[self.at::<C>(k as usize, c)]).sum();
            }
        });
    }

    /// `cg[g] =` the average of the copies of `g`.
    pub fn collect_avg_dg<const C: usize>(&self, dg: &[f64], cg: &mut [f64]) {
        self.check::<C>(dg.len(), Some(cg.len()));
        cg.par_chunks_mut(C).enumerate().for_each(|(g, out)| {
            let copies = self.glob2dg(g);
            for (c, o) in out.iter_mut().enumerate() {
                *o = copies.iter().map(|&k| dg[self.at::<C>(k as usize, c)]).sum::<f64>()
                    / copies.len() as f64;
            }
        });
    }

    /// Every copy of `g` receives `cg[g]` (global → DG).
    pub fn scatter_cg<const C: usize>(&self, cg: &[f64], dg: &mut [f64]) {
        self.check::<C>(dg.len(), Some(cg.len()));
        let nloc = self.nloc;
        dg.par_chunks_mut(C * nloc).enumerate().for_each(|(e, block)| {
            for (c, comp) in block.chunks_exact_mut(nloc).enumerate() {
                for (i, v) in comp.iter_mut().enumerate() {
                    *v = cg[self.dg2glob[e * nloc + i] as usize * C + c];
                }
            }
        });
    }

    /// Shared-DoF sum in place (DG → DG): every copy of a shared DoF
    /// receives the sum of its copies; DoFs with one copy are not touched.
    pub fn sum_shared<const C: usize>(&self, dg: &mut [f64]) {
        self.check::<C>(dg.len(), None);
        let ptr = SharedPtr(dg.as_mut_ptr());
        (0..self.shared_offsets.len() - 1).into_par_iter().for_each(|s| {
            let ptr = ptr.get();
            let copies = &self.shared_indices
                [self.shared_offsets[s] as usize..self.shared_offsets[s + 1] as usize];
            for c in 0..C {
                // SAFETY: the shared groups are disjoint sets of copies, so
                // the tasks write disjoint entries; every index is below
                // dg.len() (checked above) and `dg` is exclusively borrowed.
                unsafe {
                    let sum: f64 = copies.iter().map(|&k| *ptr.add(self.at::<C>(k as usize, c))).sum();
                    for &k in copies {
                        *ptr.add(self.at::<C>(k as usize, c)) = sum;
                    }
                }
            }
        });
    }

    /// Assembly and inverse lumped mass in one pass (TetriX's
    /// `mlt_inverse_mass`): every copy of `g` receives
    /// `(Σ copies of g) / mass[g]`, `mass` one value per global DoF shared by
    /// the components.
    pub fn mlt_inverse_mass<const C: usize>(&self, dg: &mut [f64], mass: &[f64]) {
        self.check::<C>(dg.len(), None);
        assert_eq!(mass.len(), self.n_dof, "mass length");
        let ptr = SharedPtr(dg.as_mut_ptr());
        (0..self.n_dof).into_par_iter().for_each(|g| {
            let ptr = ptr.get();
            let copies = self.glob2dg(g);
            for c in 0..C {
                // SAFETY: the copies of different DoFs are disjoint, so the
                // tasks write disjoint entries; every index is below
                // dg.len() (checked above) and `dg` is exclusively borrowed.
                unsafe {
                    let sum: f64 = copies.iter().map(|&k| *ptr.add(self.at::<C>(k as usize, c))).sum();
                    let v = sum / mass[g];
                    for &k in copies {
                        *ptr.add(self.at::<C>(k as usize, c)) = v;
                    }
                }
            }
        });
    }
}

/// The link between a space built on part of a domain (a subdomain, or the
/// facets of a boundary) and the domain space, both in DG storage: for each
/// copy `k = e·nloc + i` of the small space, its copy in the domain space
/// (`e_p·nloc_p + i_p`), and, when both are continuous, for each DoF of the
/// small space its domain DoF.
///
/// `restrict` reads the domain (for a facet space: the trace), `extend_add`
/// is its adjoint (a scatter-add into the domain).
pub struct DgRestriction {
    nloc: usize,
    parent_nloc: usize,
    parent: Vec<u32>,
    parent_dof: Option<Vec<u32>>,
}

impl DgRestriction {
    /// Copies only: `parent[k]` is the domain copy of copy `k` (`nloc` per
    /// element here, `parent_nloc` in the domain). Panics if a domain copy
    /// appears twice within one element.
    pub fn new(parent: &[usize], nloc: usize, parent_nloc: usize) -> Self {
        assert!(nloc > 0 && parent_nloc > 0, "nloc must be positive");
        assert!(
            parent.len().is_multiple_of(nloc),
            "{} copies is not a multiple of nloc = {nloc}",
            parent.len()
        );
        assert!(parent.len() <= u32::MAX as usize, "too many copies");
        for block in parent.chunks_exact(nloc) {
            let e_p = block[0] / parent_nloc;
            let mut seen = block.to_vec();
            seen.sort_unstable();
            seen.dedup();
            assert_eq!(
                seen.len(),
                nloc,
                "a domain copy appears twice in one element"
            );
            for &p in block {
                assert!(p <= u32::MAX as usize, "copy {p} exceeds u32 indices");
                assert_eq!(
                    p / parent_nloc,
                    e_p,
                    "the copies of one element come from two domain elements"
                );
            }
        }
        DgRestriction {
            nloc,
            parent_nloc,
            parent: parent.iter().map(|&p| p as u32).collect(),
            parent_dof: None,
        }
    }

    /// With the DoF map read from the two numberings (`map` this space's,
    /// `parent_map` the domain's). Panics if they disagree: two copies of
    /// one DoF here whose domain copies are different domain DoFs.
    pub fn with_numberings(
        parent: &[usize],
        nloc: usize,
        parent_nloc: usize,
        map: &DgMap,
        parent_map: &DgMap,
    ) -> Self {
        let mut r = Self::new(parent, nloc, parent_nloc);
        assert_eq!(map.num_dg_dofs(), parent.len(), "numbering length");
        assert_eq!(parent_map.num_loc_dofs(), parent_nloc, "domain numbering");
        let mut dof = vec![u32::MAX; map.num_dofs()];
        for (k, &p) in parent.iter().enumerate() {
            let (g, g_p) = (map.dg2glob(k), parent_map.dg2glob(p) as u32);
            assert!(
                dof[g] == u32::MAX || dof[g] == g_p,
                "DoF {g} has copies on domain DoFs {} and {g_p}",
                dof[g]
            );
            dof[g] = g_p;
        }
        r.parent_dof = Some(dof);
        r
    }

    /// The compact numbering of the copies taken from the domain's: the
    /// domain DoFs that have a copy here, in increasing order, numbered
    /// `0, 1, …` (the small numbering keeps the domain order). Returns that
    /// numbering and the restriction with its DoF map.
    pub fn compact(
        parent: &[usize],
        nloc: usize,
        parent_nloc: usize,
        parent_map: &DgMap,
    ) -> (DgMap, Self) {
        assert_eq!(parent_map.num_loc_dofs(), parent_nloc, "domain numbering");
        let globals: Vec<usize> = parent.iter().map(|&p| parent_map.dg2glob(p)).collect();
        let mut dofs = globals.clone();
        dofs.sort_unstable();
        dofs.dedup();
        let loc2glob: Vec<usize> = globals
            .iter()
            .map(|g| dofs.binary_search(g).expect("a collected DoF"))
            .collect();
        let map = DgMap::new(&loc2glob, nloc, dofs.len());
        let mut r = Self::new(parent, nloc, parent_nloc);
        r.parent_dof = Some(dofs.iter().map(|&g| g as u32).collect());
        (map, r)
    }

    /// Nodes per element of this space.
    pub fn num_loc_dofs(&self) -> usize {
        self.nloc
    }

    /// Number of copies of this space (`num_elements · nloc`).
    pub fn num_dg_dofs(&self) -> usize {
        self.parent.len()
    }

    /// Number of DoFs of this space (`None` without the DoF map).
    pub fn num_dofs(&self) -> Option<usize> {
        self.parent_dof.as_ref().map(Vec::len)
    }

    /// Whether the DoF map is known (both numberings continuous).
    pub fn has_numbering(&self) -> bool {
        self.parent_dof.is_some()
    }

    /// The domain copy of copy `k`.
    pub fn parent_copy(&self, k: usize) -> usize {
        self.parent[k] as usize
    }

    /// The domain DoF of DoF `g`; panics without the DoF map.
    pub fn parent_dof(&self, g: usize) -> usize {
        self.dofs()[g] as usize
    }

    fn dofs(&self) -> &[u32] {
        self.parent_dof
            .as_deref()
            .expect("this function needs both continuous numberings")
    }

    /// Index of component `c` of domain copy `p` in a `C`-component domain
    /// DG vector.
    #[inline]
    fn parent_at<const C: usize>(&self, p: usize, c: usize) -> usize {
        (p / self.parent_nloc) * C * self.parent_nloc + c * self.parent_nloc + p % self.parent_nloc
    }

    /// `dg ← parent_dg` on the copies (domain → this space; for a facet
    /// space, the trace), `C` components.
    pub fn restrict<const C: usize>(&self, parent_dg: &[f64], dg: &mut [f64]) {
        assert_eq!(dg.len(), self.parent.len() * C, "DG vector length");
        assert!(
            parent_dg.len().is_multiple_of(C * self.parent_nloc),
            "domain DG vector length"
        );
        let nloc = self.nloc;
        dg.par_chunks_mut(C * nloc)
            .enumerate()
            .for_each(|(e, block)| {
                for (c, comp) in block.chunks_exact_mut(nloc).enumerate() {
                    for (i, v) in comp.iter_mut().enumerate() {
                        *v = parent_dg[self.parent_at::<C>(self.parent[e * nloc + i] as usize, c)];
                    }
                }
            });
    }

    /// `parent_dg += dg` on the copies (the adjoint of [`Self::restrict`]),
    /// `C` components. Sequential: copies of two facets of one element may
    /// be the same domain copy.
    pub fn extend_add<const C: usize>(&self, dg: &[f64], parent_dg: &mut [f64]) {
        assert_eq!(dg.len(), self.parent.len() * C, "DG vector length");
        assert!(
            parent_dg.len().is_multiple_of(C * self.parent_nloc),
            "domain DG vector length"
        );
        let nloc = self.nloc;
        for (e, block) in dg.chunks_exact(C * nloc).enumerate() {
            for (c, comp) in block.chunks_exact(nloc).enumerate() {
                for (i, v) in comp.iter().enumerate() {
                    parent_dg[self.parent_at::<C>(self.parent[e * nloc + i] as usize, c)] += v;
                }
            }
        }
    }

    /// `cg ← parent_cg` on the DoFs (assembled vectors, `[dof][comp]`).
    pub fn restrict_cg<const C: usize>(&self, parent_cg: &[f64], cg: &mut [f64]) {
        let dofs = self.dofs();
        assert_eq!(cg.len(), dofs.len() * C, "global vector length");
        cg.par_chunks_mut(C).zip(dofs).for_each(|(out, &g_p)| {
            out.copy_from_slice(&parent_cg[g_p as usize * C..(g_p as usize + 1) * C]);
        });
    }

    /// `parent_cg += cg` on the DoFs (the adjoint of [`Self::restrict_cg`]).
    pub fn extend_add_cg<const C: usize>(&self, cg: &[f64], parent_cg: &mut [f64]) {
        let dofs = self.dofs();
        assert_eq!(cg.len(), dofs.len() * C, "global vector length");
        for (v, &g_p) in cg.chunks_exact(C).zip(dofs) {
            for c in 0..C {
                parent_cg[g_p as usize * C + c] += v[c];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Three 1D P2 elements in a chain, `0-1-2`, `2-3-4`, `4-5-6`: DoFs 2 and
    /// 4 have two copies, the others one.
    fn chain() -> DgMap {
        DgMap::new(&[0, 1, 2, 2, 3, 4, 4, 5, 6], 3, 7)
    }

    #[test]
    fn the_map_of_a_chain() {
        let m = chain();
        assert_eq!((m.num_dofs(), m.num_dg_dofs(), m.num_elements(), m.num_loc_dofs()), (7, 9, 3, 3));
        assert_eq!(m.glob2dg(2), &[2, 3]);
        assert_eq!(m.glob2dg(3), &[4]);
        assert_eq!((m.multiplicity(4), m.multiplicity(5)), (2, 1));
        assert_eq!(m.dg2glob(6), 4);
    }

    #[test]
    fn transfers_on_one_component() {
        let m = chain();
        let dg: Vec<f64> = (0..9).map(|k| k as f64).collect();
        let mut cg = vec![0.0; 7];
        m.collect_dg::<1>(&dg, &mut cg);
        assert_eq!(cg, [0.0, 1.0, 5.0, 4.0, 11.0, 7.0, 8.0]);
        m.collect_avg_dg::<1>(&dg, &mut cg);
        assert_eq!(cg, [0.0, 1.0, 2.5, 4.0, 5.5, 7.0, 8.0]);
        let mut back = vec![f64::NAN; 9];
        m.scatter_cg::<1>(&cg, &mut back);
        assert_eq!(back, [0.0, 1.0, 2.5, 2.5, 4.0, 5.5, 5.5, 7.0, 8.0]);
        let mut s = dg.clone();
        m.sum_shared::<1>(&mut s);
        assert_eq!(s, [0.0, 1.0, 5.0, 5.0, 4.0, 11.0, 11.0, 7.0, 8.0]);
        let mass = [1.0, 2.0, 4.0, 1.0, 2.0, 1.0, 4.0];
        let mut v = dg.clone();
        m.mlt_inverse_mass::<1>(&mut v, &mass);
        assert_eq!(v, [0.0, 0.5, 1.25, 1.25, 4.0, 5.5, 5.5, 7.0, 2.0]);
    }

    /// Two components: each is transferred on its own, with the DG layout
    /// `[elem][comp][node]` and the global layout `[dof][comp]`.
    #[test]
    fn transfers_on_two_components() {
        let m = chain();
        let one: Vec<f64> = (0..9).map(|k| k as f64).collect();
        let two: Vec<f64> = (0..9).map(|k| 100.0 + k as f64).collect();
        let mut dg = vec![0.0; 18];
        for e in 0..3 {
            for i in 0..3 {
                dg[e * 6 + i] = one[e * 3 + i];
                dg[e * 6 + 3 + i] = two[e * 3 + i];
            }
        }
        let (mut c1, mut c2, mut cg) = (vec![0.0; 7], vec![0.0; 7], vec![0.0; 14]);
        m.collect_dg::<1>(&one, &mut c1);
        m.collect_dg::<1>(&two, &mut c2);
        m.collect_dg::<2>(&dg, &mut cg);
        for g in 0..7 {
            assert_eq!((cg[2 * g], cg[2 * g + 1]), (c1[g], c2[g]));
        }
        let mut s = dg.clone();
        m.sum_shared::<2>(&mut s);
        let mut back = vec![0.0; 18];
        m.scatter_cg::<2>(&cg, &mut back);
        assert_eq!(s, back, "a shared sum is collect then scatter");
        let mass = [1.0, 2.0, 4.0, 1.0, 2.0, 1.0, 4.0];
        let mut v = dg.clone();
        m.mlt_inverse_mass::<2>(&mut v, &mass);
        let scaled: Vec<f64> = (0..14).map(|i| cg[i] / mass[i / 2]).collect();
        m.scatter_cg::<2>(&scaled, &mut back);
        assert_eq!(v, back);
    }

    /// The numbering of a mesh with an element that is not kept: its own DoF
    /// is dropped and the kept ones renumbered contiguously.
    #[test]
    fn from_numbering_keeps_the_given_elements() {
        let numbering = vec![vec![0, 1, 2], vec![7], vec![2, 3, 4]];
        let m = DgMap::from_numbering(&numbering, 8, &[2, 0]);
        assert_eq!((m.num_dofs(), m.num_elements()), (5, 2));
        let mut cg = vec![0.0; 5];
        m.collect_dg::<1>(&[1.0, 1.0, 1.0, 1.0, 1.0, 1.0], &mut cg);
        assert_eq!(cg.iter().filter(|&&v| v == 2.0).count(), 1, "one shared DoF");
        let full = DgMap::from_numbering(&[vec![0, 1, 2], vec![2, 3, 4]], 5, &[0, 1]);
        assert_eq!((0..6).map(|k| full.dg2glob(k)).collect::<Vec<_>>(), [0, 1, 2, 2, 3, 4]);
    }

    /// The last two elements of the chain as a subdomain: copies 3..9.
    fn tail() -> (DgMap, DgRestriction) {
        DgRestriction::compact(&[3, 4, 5, 6, 7, 8], 3, 3, &chain())
    }

    #[test]
    fn compact_numbering_of_a_subdomain() {
        let (map, r) = tail();
        assert_eq!(
            (map.num_dofs(), r.num_dofs(), r.num_dg_dofs()),
            (5, Some(5), 6)
        );
        assert_eq!(
            (0..5).map(|g| r.parent_dof(g)).collect::<Vec<_>>(),
            [2, 3, 4, 5, 6]
        );
        assert_eq!(
            (0..6).map(|k| map.dg2glob(k)).collect::<Vec<_>>(),
            [0, 1, 2, 2, 3, 4]
        );
        // The same restriction from the two numberings.
        let again = DgRestriction::with_numberings(&[3, 4, 5, 6, 7, 8], 3, 3, &map, &chain());
        assert_eq!(
            (0..5).map(|g| again.parent_dof(g)).collect::<Vec<_>>(),
            [2, 3, 4, 5, 6]
        );
    }

    #[test]
    fn restrict_and_extend_on_two_components() {
        let (_, r) = tail();
        let u: Vec<f64> = (0..18).map(|k| k as f64).collect();
        let mut s = vec![0.0; 12];
        r.restrict::<2>(&u, &mut s);
        assert_eq!(s, (6..18).map(|k| k as f64).collect::<Vec<_>>());
        let mut back = vec![0.0; 18];
        r.extend_add::<2>(&s, &mut back);
        assert_eq!(&back[6..], &u[6..]);
        assert!(back[..6].iter().all(|&v| v == 0.0));
        // Assembled vectors: DoF g of the subdomain is domain DoF g + 2.
        let ucg: Vec<f64> = (0..14).map(|k| k as f64).collect();
        let mut scg = vec![0.0; 10];
        r.restrict_cg::<2>(&ucg, &mut scg);
        assert_eq!(scg, (4..14).map(|k| k as f64).collect::<Vec<_>>());
        let mut vcg = vec![1.0; 14];
        r.extend_add_cg::<2>(&scg, &mut vcg);
        assert_eq!(
            vcg[4..],
            scg.iter().map(|v| v + 1.0).collect::<Vec<_>>()[..]
        );
    }

    /// Two "facets" of one element sharing a domain copy: the trace reads it
    /// twice, the extension adds both contributions.
    #[test]
    fn facets_sharing_a_copy_add_up() {
        // Facets {0, 1} and {1, 2} of element 0 of the chain.
        let (map, r) = DgRestriction::compact(&[0, 1, 1, 2], 2, 3, &chain());
        assert_eq!(map.num_dofs(), 3);
        let mut v = vec![0.0; 9];
        r.extend_add::<1>(&[1.0, 1.0, 1.0, 1.0], &mut v);
        assert_eq!(&v[..3], &[1.0, 2.0, 1.0]);
        let mut t = vec![0.0; 4];
        r.restrict::<1>(&[5.0, 6.0, 7.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], &mut t);
        assert_eq!(t, [5.0, 6.0, 6.0, 7.0]);
    }

    #[test]
    #[should_panic(expected = "has copies on domain DoFs")]
    fn inconsistent_numberings_panic() {
        // Here copies 0 and 1 are one DoF, in the domain two.
        let map = DgMap::new(&[0, 0, 1], 3, 2);
        DgRestriction::with_numberings(&[0, 1, 2], 3, 3, &map, &chain());
    }
}
