# ondomathx-mesh (formerly Anamesh)

Rust library for **finite element mesh handling**: from a mesh file or a parametric
description down to a global DOF numbering ready for FE assembly. Covers reference
elements, geometric elements + shape functions, mesh I/O, topology, smooth deformation
of meshes through diffeomorphisms, graph coloring for parallelism, and conforming DOF
numbering.

Crate `ondomathx-mesh` of the **OndoMathX** workspace (repository
`Ananke-Inria/OndoMathX`; siblings `ondomathx-sem`, formerly LobattoX,
`ondomathx-tetrix`, formerly TetriX, and `ondomathx-toolbox`). Until 2026-11-25
it was the separate repository Anamesh; its history was imported here. Commit
from the workspace root. Older entries below keep the old names (Anamesh,
LobattoX, TetriX, QuadratiX).
`README.md` is user-facing only; this file holds everything for development:
conventions, contracts, design decisions, and open work.

## Commands

Run all `cargo` commands from the crate root (`Anamesh/`). Tests load mesh files via
**relative paths** like `./assets/Potatoe.msh`, so the working directory matters.

```bash
cargo build
cargo test                    # all tests (integration tests live in tests/)
cargo test --test topology    # one integration-test file
cargo run --example example   # the example in examples/example.rs
cargo fmt
cargo clippy
```

Tests that write output put it under `tests/results/` (gitignored except `.gitkeep`) —
don't commit generated `.msh` files.

## Module map (`src/`)

- `reference_elements.rs` — combinatorial + geometric structure of reference cells
  (`VERTEX`, `EDGE`, `TRIANGLE`, `QUADRANGLE`, `TETRAHEDRON`, `HEXAHEDRON`). Owns the
  edge/face orientation maps (`uvw_edge_transform`, `uvw_face_transform`) that the DOF
  numbering depends on, and the facet data (`get_nfacets`, `facet_vertexes`,
  `facet_normal` from the `facet_normals` table, `facet_frame`, `centroid`; see
  "Facets, subdomains and selection").
- `geometric_elements.rs` — reference cell + Lagrange shape functions/gradients =
  `GeometricElement`; also stores the Gmsh `msh_id`. Implemented: EDGE2/EDGE3,
  TRIANGLE3/TRIANGLE6, QUADRANGLE4/QUADRANGLE9, TETRAHEDRON4/TETRAHEDRON10,
  HEXAHEDRON8/HEXAHEDRON27. `GeometricElement::tabulate(points)` returns the
  values and reference gradients of all shape functions at a point set
  (point-major, `[p * n + k]`, canonical order): the element map at fixed points
  (quadrature/GLL nodes) is then `x = Σ_k X_k φ_k` from the table (added
  2026-11-20 for LobattoX, where full tables measured ~2× faster than 1D tensor
  products).
- `diffeomorphism.rs` — the `Diffeomorphism` struct (smooth map R^inner → R^outer via
  `diffeo`/`grad_diffeo` fn pointers). `compose` for chaining maps, `grad_eval`
  applies the chain rule, `compose_grad_def` left-multiplies an element Jacobian by
  Df (the shared chain rule of all `get_element_grad_def` impls), `test_grad`
  validates against finite differences. Attach to a mesh for curved/analytic domains.
- `dof_set.rs` — `DoFSet`: layout of DOFs on a reference element (positions in
  reference coords), classified into vertex/edge/face/interior. Input to
  `UnstructuredMesh::get_numbering`.
- `topology.rs` — `Edge`/`Face` with canonical sorted-index keys so a shared entity
  hashes the same from either neighbor; `get_relative_orientation` feeds DOF
  numbering. Faces use 4 indices with a repeated last index signalling a triangle.
- `mesh.rs` — the `Mesh` trait (node/element access, `get_element_grad_def`,
  coloring, `write_msh`/`write_mesh`, default `get_unstructured_mesh`).
- `mesh/square.rs` — `Square`, structured 2D quad mesh, hardcoded 2×2 checkerboard
  4-coloring, 4 labelled boundary edge groups (0 bottom, 1 right, 2 top, 3 left; top
  and left run reversed). Optional deformation, optional `q2` flag.
- `mesh/cube.rs` — `Cube`, structured 3D hex mesh mirroring `Square`: hardcoded
  2×2×2 checkerboard 8-coloring (color = parities of i, j, k), 6 labelled
  boundary-face groups in hex face-table normal order (0 bottom z=0, 1 front y=0,
  2 left x=0, 3 right x=lx, 4 back y=ly, 5 top z=lz; corners ordered outward),
  optional deformation, optional `q2` flag (→ HEXAHEDRON27/QUADRANGLE9).
- `mesh/circle.rs` — `Circle`, structured disk mesh (square core + curved arms via
  the built-in circle map), hardcoded 4-coloring, optional extra deformation,
  optional `q2` flag.
- `mesh/unstructured_mesh.rs` — `UnstructuredMesh`, general mixed-element mesh.
  Computes indexing (by dim/label), full topology (neighbour_faces/edges/vertexes and
  their inverses), and a greedy dual-graph coloring (share-a-vertex adjacency) for
  race-free parallel assembly; rejects dangling boundary elements at construction.
  Constructors: `new_from_points_and_elements`, `new_from_msh` (Gmsh 2.x ASCII),
  `new_from_mesh` (Medit).
- `mesh/refine.rs` — `UnstructuredMesh::uniform_refine[_by(n)]`, n ≤ 100: new mesh
  + `parent_to_children` map. Children generated in reference coordinates (tensor
  split for edge/quad/hex, principal lattice for triangles, Freudenthal-Kuhn for
  tetrahedra), numbered by feeding the fine lattice as a `DoFSet` to
  `get_numbering`; node positions evaluated through the parent maps, so Q2
  curvature, labels and the attached deformation are preserved.
- `macros.rs` — float-comparison and small-vector macros (`F64_EPSILON = 1e-10`).

## Contracts

- **`get_element_grad_def(el, uvw, grad_def)`** OVERWRITES `grad_def` with the
  Jacobian ∂x/∂u of the COMPLETE element map (undeformed map composed with any
  attached deformation), row-major, exact shape geo_dim × element reference dim —
  quad cell in 2D → 2×2, boundary edge → 2×1 (the tangent). Each mesh type
  implements it; the deformation chain rule is shared through
  `Diffeomorphism::compose_grad_def`. FD-validated in `tests/grad_def.rs`.
- **`get_element_def(el, uvw, def)`** (added 2026-11-20) overwrites
  `def[..geo_dim]` with the image x(uvw) of the same COMPLETE map that
  `get_element_grad_def` differentiates. Default: interpolation of the
  element's geometric nodes, then the attached deformation (exact for Square,
  Cube, UnstructuredMesh); `Circle` overrides it with circle_map ∘ Q on the
  element's own region branch. FD-validated against `get_element_grad_def`
  for every mesh type in `tests/grad_def.rs`.
- **`is_mapped_element(el)`** (added 2026-11-20): `true` when the complete
  map is not the Lagrange interpolation of the element's affine/Q1/Q2
  geometric nodes (analytic map or attached deformation). Default:
  `get_deformation().is_some()`; `Circle`: arms always, inner-square cells only
  if deformed. A converted `UnstructuredMesh` is never mapped (only the nodes
  are transferred).
- **`get_tensor_numbering(n)`** (added 2026-11-20): continuous numbering of a
  tensor DoF layout with `n[d]` DoFs per direction on every volume element,
  local index x-fastest; only volume elements are guaranteed to be numbered.
  Default: `get_unstructured_mesh()` then `UnstructuredMesh`'s version, a
  tensor `DoFSet` through `get_numbering` (same count in every direction,
  panics otherwise, `DoFSet` symmetry). `Square`/`Cube` override it with their
  structured `get_numbering` (anisotropic counts allowed). Validated
  geometrically (copies coincide, distinct DoFs distinct) in
  `tests/tensor_numbering.rs`.
- **`grad_diffeo(params, xyz, grad)`** WRITES the Jacobian Df row-major
  `outer_dim × inner_dim`; it never reads or multiplies the buffer. All chain-rule
  products are done by the library (`grad_eval`, `compose_grad_def`).
- **Tolerances are reference-space only**: the `eq!`/`leq!`/… macros and
  `F64_EPSILON` are valid only on reference coordinates (everything O(1)); never
  apply them to physical coordinates.
- **Canonical internal node ordering**, derived from the topology tables: vertices
  first (`indexes[..nvertexes]` are always the corners), then edge nodes in
  edge-table order, then face nodes, then interior. File-format deviations (Gmsh
  TET10/HEX27, Medit HexahedraQ2) are quarantined in permutation tables in the
  readers/writers, with inverse pairs guaranteeing round-trips.
- **Coordinates are always `[f64; 3]`** (also `uvw`); lower dimensions embed with
  trailing zeros. Diffeomorphism `params: Vec<f64>` carries per-map constants since
  plain `fn` pointers cannot capture.
- **Coloring** is defined only for elements of the highest topological dimension;
  all indices exchanged through the coloring API are global element indices.

## Key workflow: global DOF numbering

`UnstructuredMesh::get_numbering(&dof_set) -> (numbering, n_dof)` where
`numbering[element][local_dof]` is the global index. Iterates highest-dim elements
first, assigns fresh indices to vertex/edge/face DOFs on first encounter (reusing via
precomputed orientation), always fresh for volume interiors, then backfills lower-dim
boundary elements from their neighbors. Conforming, orientation-aware, works for P1
and Q2, supports mixed-dimension meshes.

## Design decisions (interview 2026-07-23)

- **Purpose**: mesh layer for the OndoMathX solvers — optimize for what they need
  (quad/hex meshes, orientation-aware numbering, coloring), not general meshing.
- **Eager construction**: a constructed `UnstructuredMesh` is always fully
  queryable (indexing + topology + coloring computed up front).
- **Panic = bug, Result = I/O**: asserts for programming errors; file parsing must
  return proper errors (rewrite pending, see open work).
- **Pre-1.0**: break the API freely; the only consumers are sibling crates.
- **Founding principle**: plain `fn`-pointer tables + `params`, no capturing
  closures, no trait objects, no generics over `Fn`. Linear algebra stays
  hand-rolled on row-major `&[f64]` slices (≤3×3) — **no nalgebra** (tried and
  removed once; column-major + heap/dispatch costs don't pay off at these sizes).
- **`Mesh::get_element` returns by value** — that's what lets parametric meshes
  synthesize elements on demand; `get_element_as_ref` is the hot-loop path on
  `UnstructuredMesh`. Labels stay bare `usize`.
- **Geometric order**: Q2 now, Q3later with handwritten tables; the
  multi-node-per-edge ordering and table-production conventions are decided when the
  first Q3 element is implemented. Field order is already unbounded via `DoFSet`
  (arbitrary positions, e.g. GLL points).
- **Cell zoo**: PRISM and PYRAMID (Gmsh 6, 7) planned as geometry/topology/I/O-only
  citizens. Mixed-cell numbering (a "DoF family" with one DoFSet per cell type and
  interface-compatibility validation) is deferred until a hybrid mesh needs it; the
  `DoFSet` per-face symmetry asserts get relaxed only as part of that work.
- **Dimension inference**: coordinate-scan heuristic (nonzero y ⇒ 2D, nonzero z ⇒
  3D) stays the default; planned: optional explicit `geometric_dimension` and loud
  panics on unsupported (geo, topo) pairs.
- **Boundary model**: labelled lower-dim elements are THE boundary representation;
  they connect to volumes on demand through the facet API (`get_parent_facet`,
  see "Facets, subdomains and selection"). A mesh whose boundary elements are
  incomplete is completed by `with_boundary_facets`.

- **Skeleton numbering**: deferred; sketched as
  `get_skeleton_numbering(face_dof_set)` numbering DOFs on every mesh face
  (hybrid/mortar/HDG-type methods), reusing the face tables and orientation
  machinery. Nothing built today may conflict with it.
- **Coloring**: greedy largest-degree-first on the share-a-vertex graph is enough;
  parametric meshes keep hardcoded optimal 4-colorings as fast paths.
- **I/O scope frozen**: Gmsh 2.x ASCII (read; writes always 2.2) + Medit ASCII;
  no Gmsh 4.x, no binary formats until a concrete workflow requires it.
- **Round-trip invariants** (documented contract, enforced by tests): `.msh`
  write→read is the identity (nodes, element order, labels, connectivity, internal
  node ordering); `.mesh` write→read preserves the mesh up to element reordering
  (grouped by type; always written as dimension 3 with z = 0 and vertex refs 0).

## Facets, subdomains and selection (decided and implemented 2026-12-03)

**Terminology.** A **facet** is an element's entity of dimension d − 1: an
edge in 2D, a face in 3D. Names that mean dimension d − 1 say "facet"; "face"
and "edge" keep their strict meaning (`Face`, `Edge`, `get_neighbour_faces`,
`faces_neighbour`, `uvw_face_transform`, `DoFSet::dof_on_faces`). Facet indices
are edge indices in 2D and face indices in 3D.

**Labels of the parametric meshes.** A boundary label is the local facet index
in the parent element. `Square`: 0 bottom, 1 right, 2 top, 3 left (= C++
`SquareBndy`). `Cube`: 0 z=0, 1 y=0, 2 x=0, 3 x=lx, 4 y=ly, 5 z=lz (hexahedron
face table); from C++ `CubeBndy`: 0→0, 1→1, 2 (x=1)→3, 3 (y=1)→4, 4 (x=0)→2,
5→5. `Circle`: one boundary label 0. Volume label 0 in all three; they create
all their boundary elements. Parts of the volume or of a boundary are selected
by indicator (below), not by new labels.

**`ReferenceElement`.** `get_nfacets()`; `facet_vertexes(f)` (local vertices
in table order; a triangular face: its 3 vertices); `facet_normal(f)` (the
field `normals` is renamed `facet_normals`: unit outward normal per facet);
`facet_frame(f) -> (origin, d1, d2)` (uvw = origin + s·d1 + t·d2 maps the
facet's own reference element onto the facet, the convention of
`uvw_face_transform`; d2 = 0 for an edge); `centroid()` (mean of the vertices).

**Facet DoFs seen from both sides (checked 2026-12-05).**
`dof_on_edges[e][o]` / `dof_on_faces[f][o]` (and the `dof_strictly_in_*`
lists `get_numbering` uses) list a facet's DoFs in the same order from both
sides, with `o` = `FacetSide::orientation`, **provided `pos_list` visits the
DoFs of every facet in the order of that facet's frame** (from table vertex 0,
along table vertex 1 fastest, then towards the last one). Lattice/tensor
orders, i fastest (sem's GLL points, TetriX), satisfy it: checked on every
interior facet of `Cube.mesh` P2–P4, Heart P3, hexahedra Q2–Q3, quadrangles
Q2. Vertex-first orders do not where a facet runs against the vertex numbering
(quadrangle edge 2 = [3, 2], hexahedron face 4 = [3, 2, 6, 7]): Quad9 order 6
of 21 interior-facet DoFs mismatched, Hex27 order 36 of 180; tetrahedra are
not affected (their face tables are increasing). `get_numbering` is correct
for the orders in use (P2–P5 tetrahedra, Q2–Q4 hexahedra, Heart P4: every copy
of a global DoF at the same point). A `dof_on_facet` sorting by canonical
coordinates (independent of `pos_list` order) was written and removed as
unused (2026-12-03).

**`UnstructuredMesh`: facet topology.**
- `pub struct FacetSide { element, local, orientation }` (`Copy`, `Ord`):
  `orientation` is that of the element's local facet relative to the facet's
  canonical key (`Edge/Face::get_orientation`, what `get_numbering` uses),
  computed on demand; nothing new is stored.
- `get_nfacets()`; `get_facet_sides(facet)` (1 side on ∂Ω, 2 inside);
  `get_parent_facet(boundary_el)` (was `get_parent_face`, first side);
  `get_boundary_facets()` (was `get_boundary_faces`: every facet with a single
  volume neighbour, element attached or not); `get_interface_facets(a, b) ->
  Vec<[FacetSide; 2]>` (facets between volume labels a (side 0) and b).
- Parametric meshes reach them through `get_unstructured_mesh()` (topology
  built once), as sem's `boundary_mask` does.

**`UnstructuredMesh::with_boundary_facets(label: Fn(&[f64; 3], usize) ->
usize) -> UnstructuredMesh`.** A copy with one element of dimension d − 1 for
every boundary facet that has none. Type: Tet4 → Triangle3, Tet10 → Triangle6,
Hex8 → Quad4, Hex27 → Quad9; Tri3/Quad4 → Edge2, Tri6/Quad9 → Edge3. Nodes:
the volume element's nodes on the facet (found by the Lagrange property, no
node created), so the facet map is the exact trace of the volume map. Outward
orientation: the vertex order is reversed when the facet's own normal points
against `facet_normal` ((v1 − v0) × (v3 − v0) in 3D, the tangent turned
clockwise in 2D: the convention of `Square`/`Cube`). Label: `label(x,
volume_label)`, x the facet centroid (deformation included). New elements come
after the existing ones (indices unchanged); nodes and deformation kept; the
mesh is rebuilt by `new_from_points_and_elements`. Not now:
`with_interface_facets(a, b, label)` (interior faces between regions).

**`Mesh` trait: selection by indicator (default methods, every mesh).**
`select_elements(dim, Fn(&[f64; 3]) -> bool)` and
`select_elements_with_label(dim, Fn(&[f64; 3], usize) -> bool)`: the elements
of dimension `dim` whose barycenter x (get_element_def at the reference
centroid: deformation included, exact on curved elements; [f64; 3] with z = 0
in 2D) satisfies the indicator; `_with_label` also passes the element's own
label. A cut element is decided by its barycenter (staircase boundary, as in
C++). `dim` = d: a volume subdomain (C++ `getSubDomainFESpace`); `dim` = d − 1:
part of the boundary elements, their volume side by `get_parent_facet`.
Generic over `Fn` (exception to the founding principle: setup only, like
`set_labels`), `where Self: Sized`.

**Heart.mesh facts (measured 2026-12-03).** 47717 tetrahedra in 4 regions
(labels 100: 16646, 101: 12831, 102: 4879, 200: 13361); 11288 triangles = its
10220 boundary faces (complete: `with_boundary_facets` adds none) + 1068 of
its 1962 faces between regions; the 894 others have no triangle, and Vizir's
1788 "missing faces" are these, once per side.

**Tests** (`tests/facets.rs`, 8): reference facets (unit outward normals,
frames onto the facet vertices); interface facets of a cube cut in two labels; for one curved
element of each of the 8 types, the completed facets are the traces of the
volume map at non-node points, outward, one per local facet; the completed
cube boundary has the Cube's node sets, area and orientation (Q1 and Q2);
the Square's convention; Heart: nothing to add, and without its triangles the
completion restores the 10220 boundary ones (node sets, labels, outward,
numbering unchanged); selection agrees between `Square`/`Cube` and their
unstructured view (with and without a deformation, Q1/Q2, both dimensions),
by label, and on `Circle`'s curved boundary.

**Later.** `extract(elements) -> (UnstructuredMesh, node_map)` for surface or
subdomain output; `with_interface_facets`.

## Status

- P1 and P2/Q2 elements working end-to-end: shape functions, mesh I/O (with Gmsh and
  Medit node-ordering permutations), topology, coloring, DOF numbering.
- `get_element_grad_def` contract unified and deformation composition fixed
  (2026-07-23): overwrite semantics, exact shapes, `compose_grad_def` shared chain
  rule; regression + FD coverage in `tests/grad_def.rs`.
- Parametric meshes: `Square`, `Circle` and `Cube` (all with `q2` option; `Cube`
  added 2026-07-25).
- Uniform refinement (2026-07-24): factor n for all cell types, Q2-preserving,
  conforming via the `get_numbering` machinery; extensive coverage + visual
  outputs in `tests/refine.rs`.
- Repeated tetrahedron refinement made shape-regular (2026-11-26): the odd
  Freudenthal-Kuhn paths had corners 2 and 3 swapped to get a positive
  Jacobian, which breaks the Kuhn vertex order the next refinement relies
  on, so the elements degenerated at each level (worst ‖G‖‖G⁻¹‖ of
  `Cube.mesh` 5.5 → 9.5 → 17 → 24 → 44). They are now shifted cyclically
  (`rotate_left(1)`, an odd symmetry of the Kuhn simplex; the only odd
  reorderings that keep the shapes bounded): the shapes stay in a finite set.
  Regression test `cube_tet_repeated_refinement_is_shape_regular` (factor 2 ×
  3 levels, factor 3 × 2 levels). Found by the P2⁺ convergence example of
  `ondomathx-tetrix`.
- `Circle` arm map replaced by an O-grid map (2026-07-28): the old
  angle-preserving radial blend `r_new = r + t·(R−r)` had a zero radial
  derivative at the four points where the diagonals meet the circle, so the Q2
  elements touching them had det J = 0 at that corner (and `uniform_refine_by(3)`
  produced inverted children there). The new `arm_map` blends each center ray
  linearly between its inner-square boundary point and the circle point at
  angle driven by the transverse coordinate (θ = s·π/4 in the arm frame);
  Jacobian nonzero on the closed arms, boundary vertices uniformly spaced in
  angle, and the `get_node_ref` pre-warp became unnecessary and was removed.

## Known asset issues (found 2026-07-24)

- **Dangling boundary elements are now rejected at construction** (resolved
  2026-07-24). `assets/Potatoe.msh` contained 19 edge elements whose vertex pair
  was not an edge of any quad (geometry polylines meshed at a different
  resolution than the cells); `get_numbering` — and therefore `uniform_refine` —
  panicked on them. The invariant *every lower-dimensional element is the trace
  of an element of the highest topological dimension* is now enforced by
  `check_dangling_elements` in `new_from_points_and_elements` (loud panic), and
  the 19 edges were stripped from the asset (now 116 edges + 816 quads + 12
  points; 901 nodes unchanged).
- **`assets/Fractals.msh` is Gmsh 2.1** (resolved 2026-07-24): `new_from_msh` now
  accepts any ASCII 2.x version (the `$Nodes`/`$Elements` structure is identical
  across 2.0–2.2) and rejects binary files (file-type ≠ 0). The writer still
  emits 2.2. Fractals is the triangle asset with a conforming boundary, used in
  `tests/refine.rs`.

## Open work (roadmap order)

1. ~~**`get_parent_face`**~~ — done (2026-11-20), renamed `get_parent_facet`
   (2026-12-03, with `get_boundary_facets`; see "Facets, subdomains and
   selection"). `get_parent_edge` (edges of 3D meshes) is still open.
2. **Parser rewrite** — `MeshError` with file path + line number instead of unwrap
   panics, `split_whitespace` + `\r` robustness, single-pass reading, and full
   semantic validation (index ranges, counts vs headers, tag consistency).
3. **VERTEX1** — geometric element for Gmsh point elements (msh id 15), read/write,
   so labelled points survive I/O and can be numbered (the dim-0 numbering path
   already exists).
4. **Explicit `geometric_dimension` override** + loud panics on unsupported
   (geo, topo) pairs.
5. **Prism + pyramid** — reference/geometric elements, topology, I/O (numbering
   deferred, see design decisions).
6. **Drop `serde`/`serde_json`** — unused; re-add only with an actual serialization
   design.
7. **Docs/tests** — document the tolerance rule and round-trip invariants in-code;
   extend round-trip tests to every supported element type in both formats.

Later, unordered: Cylinder, Ball/Sphere, Annulus, Triangle domain, Ventricle,
structured tri/tet meshes of square and cube; Split (tri/tet → quad/hex); DOF
renumbering for locality; Skeleton numbering; mixed-cell DoF family; Q3 elements.
