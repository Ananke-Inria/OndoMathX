//! # ondomathx-sem
//!
//! Matrix-free spectral elements on quadrangle and hexahedron meshes:
//! Gauss–Lobatto (GLL) Lagrange elements of arbitrary order, operator
//! application without assembly, and the building blocks of explicit time
//! stepping for wave problems (acoustics, elastodynamics); the time loops
//! themselves live in the examples.
//!
//! Meshes come from [`ondomathx_mesh`]; 1D GLL data and the batched sum-factorized
//! derivative kernels come from [`lobatto`].

pub mod element;
pub mod engine;
pub mod facet;
pub mod geometry;
pub mod io;
pub mod kernels;
pub mod mixed;
pub mod operators;
pub mod ops;
pub mod space;

pub use element::operator::{Batch, ElementOperator, PointSet};
pub use engine::{PointIn, PointKernel, PointOut};
pub use facet::FacetSpace;
pub use geometry::{cofactor, det, GeoStorage};
pub use mixed::Pointwise;
pub use element::quadrature::{Gl, Gll, Quad2, Quad3, Quadrature, Rule, Sweep};
pub use element::shape::{Gll2, Gll3, Iso2, Iso3, Shape};
pub use space::{GeoKind, InverseMass, Numbering, Space, SpaceBuilder};
pub use io::io_vizir::VizirWriter;
pub use io::io_vtk::{VtkField, VtkWriter};
