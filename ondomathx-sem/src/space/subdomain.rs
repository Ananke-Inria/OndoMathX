//! Subdomains: a space on part of the mesh's elements
//! ([`SpaceBuilder::elements`](super::SpaceBuilder::elements)) and its link
//! to the space on the whole mesh (`DgRestriction`).

use ondomathx_mesh::mesh::Mesh;
use ondomathx_toolbox::numbering::DgRestriction;

use crate::element::shape::Shape;

use super::{Numbering, Space};

impl<const D: usize, S: Shape<D>> Space<D, S> {
    /// The link from this space (the domain) to `sub`, a space of the same
    /// shape built from the same mesh on part of its elements: for each copy
    /// of `sub`, the copy of the same node of the same mesh element here,
    /// and, when both spaces are continuous, the DoF map.
    ///
    /// Panics if `sub` has an element this space has not, or if the two
    /// numberings disagree (e.g. `sub` built from another mesh).
    pub fn restriction_to(&self, sub: &Space<D, S>) -> DgRestriction {
        let nloc = Self::NLOC;
        let mut storage = vec![usize::MAX; self.mesh_elem.iter().max().map_or(0, |m| m + 1)];
        for (e, &m) in self.mesh_elem.iter().enumerate() {
            storage[m] = e;
        }
        let parent: Vec<usize> = (0..sub.num_elements())
            .flat_map(|e| {
                let m = sub.mesh_element(e);
                let e_p = storage.get(m).copied().unwrap_or(usize::MAX);
                assert!(
                    e_p != usize::MAX,
                    "mesh element {m} is not in the domain space"
                );
                (0..nloc).map(move |i| e_p * nloc + i)
            })
            .collect();
        match (sub.continuous_map(), self.continuous_map()) {
            (Some(map), Some(parent_map)) => {
                DgRestriction::with_numberings(&parent, nloc, nloc, map, parent_map)
            }
            _ => DgRestriction::new(&parent, nloc, nloc),
        }
    }

    /// The space on the mesh elements `elements` (a subdomain, e.g.
    /// `mesh.select_elements(D, indicator)`) with its link to this space.
    /// Same numbering kind as this space, stored node geometry, no declared
    /// quadrature; for more, use [`Space::builder`] with
    /// [`SpaceBuilder::elements`](super::SpaceBuilder::elements) and
    /// [`Space::restriction_to`]. `mesh` is the one this space was built from.
    pub fn subspace<M: Mesh>(&self, mesh: &M, elements: &[usize]) -> (Space<D, S>, DgRestriction) {
        let numbering = if self.has_numbering() {
            Numbering::Continuous
        } else {
            Numbering::None
        };
        let sub = Space::builder(mesh)
            .elements(elements)
            .numbering(numbering)
            .build();
        let link = self.restriction_to(&sub);
        (sub, link)
    }
}
