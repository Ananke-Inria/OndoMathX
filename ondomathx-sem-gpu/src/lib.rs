//! f32 GPU kernels (CubeCL) for `ondomathx-sem`: element products and the
//! leapfrog update on Q1 hexahedra (straight edges, no deformation attached),
//! coefficients constant by element, for two physics ([`Physics`]):
//! isotropic elasticity (3 components) and acoustics (1 component).
//!
//! The CPU crate does the setup in f64 (mesh, numbering, mass, source, time
//! step) and stays the reference; [`GpuSpace`] uploads, once, what the kernels
//! need, all from the public API of `ondomathx_sem::Space`:
//! - per element, the 21 coefficients of the trilinear map (from the 8
//!   corners, in f64), from which the kernels recompute the deformation
//!   gradient `F`, its cofactors and the Jacobian `J = det F` at every point
//!   ([`geometry`]); and the physical coefficients (λ, μ or 1/ρ);
//! - the 1D tables from lobatto: GLL points and weights on `[0, 1]`, `D`;
//! - the copies of each distinct node (`Space::continuous_map`) and the
//!   inverse lumped mass per distinct node.
//!
//! Two thread layouts ([`layout`]), the default chosen per physics
//! ([`GpuSpace::default_variant`]); the others stay available
//! ([`GpuSpace::mlt_local_with`]) for comparisons.

pub mod acoustic;
pub mod elastic;
pub mod geometry;
pub mod layout;
pub mod sweep_hc;
pub mod sweep_table;
pub mod update;

use cubecl::client::Client;
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::Device;
use ondomathx_mesh::diffeomorphism::Diffeomorphism;
use ondomathx_mesh::mesh::cube::Cube;
use ondomathx_mesh::mesh::{Mesh, UnstructuredMesh};
use ondomathx_sem::{GeoKind, Iso3, Space};

/// The physics of a [`GpuSpace`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Physics {
    /// `∫ σ(u) : ε(v)`, `σ = λ tr(ε) I + 2μ ε`; 3 components; λ, μ by element.
    Elastic,
    /// `∫ (1/ρ) ∇p·∇q`; 1 component; ρ by element.
    Acoustic,
}

/// How the element product runs on the GPU (one element per cube).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    /// One thread per node, `D` from shared memory.
    NodeTable,
    /// One thread per line of nodes, `D` from shared memory.
    LineTable,
    /// One thread per line of nodes, hard-coded sweeps (4, 5, 7 or 8 points).
    LineHardCoded,
}

impl Variant {
    pub const ALL: [Variant; 3] = [Variant::NodeTable, Variant::LineTable, Variant::LineHardCoded];
}

/// The GPU data of a continuous Q1 space for one physics.
pub struct GpuSpace {
    client: Client,
    physics: Physics,
    n: usize,
    n_elem: usize,
    n_unique: usize,
    n_copies: usize,
    geo: Handle,
    coef: Handle,
    tab: Handle,
    offs: Handle,
    copies: Handle,
    inv_mass: Handle,
    first_copy: Vec<usize>,
}

/// The 21 coefficients `b₁ b₂ b₃ c₁ c₂ c₃ d` of the trilinear map from its 8
/// corners `x[i + 2j + 4k]` (`i, j, k ∈ {0, 1}`), see [`geometry`].
pub fn trilinear_coefficients(x: &[[f64; 3]; 8]) -> [f64; 21] {
    let mut p = [0.0; 21];
    for a in 0..3 {
        let v = |i: usize, j: usize, k: usize| x[i + 2 * j + 4 * k][a];
        p[a] = v(1, 0, 0) - v(0, 0, 0);
        p[3 + a] = v(0, 1, 0) - v(0, 0, 0);
        p[6 + a] = v(0, 0, 1) - v(0, 0, 0);
        p[9 + a] = v(0, 1, 1) - v(0, 1, 0) - v(0, 0, 1) + v(0, 0, 0);
        p[12 + a] = v(1, 0, 1) - v(1, 0, 0) - v(0, 0, 1) + v(0, 0, 0);
        p[15 + a] = v(1, 1, 0) - v(1, 0, 0) - v(0, 1, 0) + v(0, 0, 0);
        p[18 + a] = v(1, 1, 1) - v(1, 1, 0) - v(1, 0, 1) - v(0, 1, 1) + v(1, 0, 0) + v(0, 1, 0) + v(0, 0, 1)
            - v(0, 0, 0);
    }
    p
}

impl GpuSpace {
    /// Isotropic elasticity on `space`: `lame(e)` = (λ, μ) of storage element
    /// `e`; `inv_mass` = `InverseMass::diagonal()` (one value per stored node).
    pub fn elastic<const N: usize>(
        space: &Space<3, Iso3<N>>,
        lame: impl Fn(usize) -> (f64, f64),
        inv_mass: &[f64],
    ) -> Self {
        let coef = (0..space.num_elements())
            .flat_map(|e| {
                let (l, m) = lame(e);
                [l as f32, m as f32]
            })
            .collect();
        Self::build(space, Physics::Elastic, coef, inv_mass)
    }

    /// Acoustics on `space`: `rho(e)` = density of storage element `e`;
    /// `inv_mass` = `InverseMass::diagonal()` (one value per stored node).
    pub fn acoustic<const N: usize>(space: &Space<3, Iso3<N>>, rho: impl Fn(usize) -> f64, inv_mass: &[f64]) -> Self {
        let coef = (0..space.num_elements()).map(|e| (1.0 / rho(e)) as f32).collect();
        Self::build(space, Physics::Acoustic, coef, inv_mass)
    }

    /// Uploads the data of `space` (Q1 or affine hexahedra, continuous
    /// numbering) for the default device. Panics on Q2 or mapped elements, if
    /// the nodes are not the image of the trilinear map of the corners, or if
    /// an element needs more shared memory than the device has.
    fn build<const N: usize>(space: &Space<3, Iso3<N>>, physics: Physics, coef: Vec<f32>, inv_mass: &[f64]) -> Self {
        assert!(
            space.elements(GeoKind::Q2).is_empty() && space.elements(GeoKind::Mapped).is_empty(),
            "GpuSpace: Q1 hexahedra only (no Q2, no deformation attached)"
        );
        let map = space
            .continuous_map()
            .expect("GpuSpace: the space needs Numbering::Continuous");
        let n = N;
        // The node layout loads the 21 coefficients with one thread each.
        assert!(n >= 3, "GpuSpace: at least 3 points per direction (order ≥ 2)");
        let nl = n * n * n;
        let n_elem = space.num_elements();
        assert_eq!(inv_mass.len(), space.num_dg_dofs(), "inverse mass length");
        let nc = match physics {
            Physics::Elastic => 3,
            Physics::Acoustic => 1,
        };

        // Geometry: the corners, the coefficients, a check at every node.
        let xs = space.sample::<3>(|x| x);
        let xi = space.points_1d(0).to_vec();
        let corner = |i: usize, j: usize, k: usize| (i * (n - 1)) + n * (j * (n - 1)) + n * n * (k * (n - 1));
        let mut geo = Vec::with_capacity(21 * n_elem);
        for e in 0..n_elem {
            let at = |node: usize| -> [f64; 3] { core::array::from_fn(|c| xs[e * 3 * nl + c * nl + node]) };
            let x: [[f64; 3]; 8] = core::array::from_fn(|v| corner(v & 1, (v >> 1) & 1, v >> 2)).map(at);
            let p = trilinear_coefficients(&x);
            let scale = p.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            for node in 0..nl {
                let [i, j, k] = Space::<3, Iso3<N>>::multi_index(node);
                let (s, t, r) = (xi[i], xi[j], xi[k]);
                let q = at(node);
                for a in 0..3 {
                    let pred = x[0][a]
                        + p[a] * s
                        + p[3 + a] * t
                        + p[6 + a] * r
                        + p[9 + a] * t * r
                        + p[12 + a] * s * r
                        + p[15 + a] * s * t
                        + p[18 + a] * s * t * r;
                    assert!(
                        (pred - q[a]).abs() <= 1e-10 * scale.max(1e-300),
                        "GpuSpace: element {e} is not trilinear (node {node})"
                    );
                }
            }
            geo.extend(p.iter().map(|&v| v as f32));
        }

        // 1D tables from lobatto: D (n²), weights (n), points (n), on [0, 1].
        let d = lobatto::tables::derivative_matrix_dyn(&xi, &xi);
        let mut tab: Vec<f32> = d.iter().flatten().map(|&v| v as f32).collect();
        tab.extend(space.weights_1d(0).iter().map(|&v| v as f32));
        tab.extend(xi.iter().map(|&v| v as f32));

        // Copies of each distinct node, component-0 indices.
        let n_unique = map.num_dofs();
        let mut offs = Vec::with_capacity(n_unique + 1);
        let mut copies = Vec::with_capacity(space.num_dg_dofs());
        let mut first_copy = Vec::with_capacity(n_unique);
        let mut inv_u = Vec::with_capacity(n_unique);
        offs.push(0u32);
        for g in 0..n_unique {
            let c = map.glob2dg(g);
            assert!(c.len() <= 8, "GpuSpace: a node with more than 8 copies");
            for &k in c {
                let k = k as usize;
                copies.push(((k / nl) * nc * nl + k % nl) as u32);
            }
            offs.push(copies.len() as u32);
            let k0 = c[0] as usize;
            first_copy.push((k0 / nl) * nc * nl + k0 % nl);
            inv_u.push(inv_mass[k0] as f32);
        }

        let client = Device::default().client();
        let up = |v: &[f32]| client.create_from_slice(f32::as_bytes(v));
        let (geo, coef, tab, inv_mass) = (up(&geo), up(&coef), up(&tab), up(&inv_u));
        let offs = client.create_from_slice(u32::as_bytes(&offs));
        let n_copies = copies.len();
        let copies = client.create_from_slice(u32::as_bytes(&copies));
        let space = GpuSpace {
            client,
            physics,
            n,
            n_elem,
            n_unique,
            n_copies,
            geo,
            coef,
            tab,
            offs,
            copies,
            inv_mass,
            first_copy,
        };
        let max = space.client.properties().hardware.max_shared_memory_size;
        assert!(
            space.shared_bytes() <= max,
            "GpuSpace: {physics:?} with {n} points per direction needs {} bytes of shared memory per element, the device has {max}",
            space.shared_bytes()
        );
        space
    }

    /// The compute client (device name, synchronisation).
    pub fn client(&self) -> &Client {
        &self.client
    }

    /// The physics.
    pub fn physics(&self) -> Physics {
        self.physics
    }

    /// Components of the unknown: 3 (elastic) or 1 (acoustic).
    pub fn components(&self) -> usize {
        match self.physics {
            Physics::Elastic => 3,
            Physics::Acoustic => 1,
        }
    }

    /// Points per direction.
    pub fn points(&self) -> usize {
        self.n
    }

    /// Values of a stored vector, `components · n_elem · n³`.
    pub fn len(&self) -> usize {
        self.components() * self.n_elem * self.n * self.n * self.n
    }

    /// Whether the space has no element.
    pub fn is_empty(&self) -> bool {
        self.n_elem == 0
    }

    /// Shared memory of one element's cube, both layouts, in bytes: the
    /// values (C·n³), the gradients then fluxes (3C·n³), the 21 coefficients
    /// and the physical ones, the tables (n² + 2n).
    pub fn shared_bytes(&self) -> usize {
        let (n, c) = (self.n, self.components());
        let coef = match self.physics {
            Physics::Elastic => 2,
            Physics::Acoustic => 1,
        };
        4 * (4 * c * n * n * n + 21 + coef + n * n + 2 * n)
    }

    /// Whether `variant` exists for this number of points.
    pub fn supports(&self, variant: Variant) -> bool {
        variant != Variant::LineHardCoded || matches!(self.n, 4 | 5 | 7 | 8)
    }

    /// The layout used by [`GpuSpace::mlt_local`], the fastest measured
    /// (M4 Pro, orders 3–7, see the design record): elasticity per node
    /// (12·n³ floats of shared memory per element leave too few line
    /// threads per core); acoustics per line, hard-coded sweeps when they
    /// exist, from 5 points (with 4 points the three layouts are within
    /// 10 % and per node is ahead).
    pub fn default_variant(&self) -> Variant {
        match self.physics {
            Physics::Elastic => Variant::NodeTable,
            Physics::Acoustic if self.n <= 4 => Variant::NodeTable,
            Physics::Acoustic if self.supports(Variant::LineHardCoded) => Variant::LineHardCoded,
            Physics::Acoustic => Variant::LineTable,
        }
    }

    /// A stored vector (f64 → f32).
    pub fn upload(&self, v: &[f64]) -> Handle {
        assert_eq!(v.len(), self.len(), "vector length");
        let w: Vec<f32> = v.iter().map(|&x| x as f32).collect();
        self.client.create_from_slice(f32::as_bytes(&w))
    }

    /// A stored vector of zeros.
    pub fn zeros(&self) -> Handle {
        self.upload(&vec![0.0; self.len()])
    }

    /// Reads a stored vector back (f32 → f64).
    pub fn download(&self, h: &Handle) -> Vec<f64> {
        let bytes = self.client.read_one(h.clone()).expect("GPU read");
        f32::from_bytes(&bytes).iter().map(|&x| x as f64).collect()
    }

    /// Zeros, one value per distinct node and component (the increment `w` of
    /// [`GpuSpace::leapfrog_update`]).
    pub fn zeros_per_node(&self) -> Handle {
        let w = vec![0.0f32; self.components() * self.n_unique];
        self.client.create_from_slice(f32::as_bytes(&w))
    }

    /// A continuous stored vector reduced to one value per distinct node and
    /// component, `[node][comp]` (e.g. the source `M⁻¹F` of the update).
    pub fn per_node(&self, v: &[f64]) -> Handle {
        assert_eq!(v.len(), self.len(), "vector length");
        let (nl, nc) = (self.n * self.n * self.n, self.components());
        let w: Vec<f32> = self
            .first_copy
            .iter()
            .flat_map(|&i0| (0..nc).map(move |c| v[i0 + c * nl] as f32))
            .collect();
        self.client.create_from_slice(f32::as_bytes(&w))
    }

    /// Waits for the queued kernels.
    pub fn sync(&self) {
        cubecl::future::block_on(self.client.sync()).expect("GPU sync");
    }

    fn arg(h: &Handle, n: usize) -> BufferArg {
        unsafe { BufferArg::from_raw_parts(h.clone(), n) }
    }

    /// `groups` cubes as a grid within the device's limit per dimension
    /// (65 535 on Metal/wgpu): `(x, y)` with `x·y ≥ groups`. The kernels use
    /// the linear position (`CUBE_POS`, `ABSOLUTE_POS`) and skip the cubes
    /// past the end.
    fn grid(&self, groups: usize) -> CubeCount {
        let (mx, my, _) = self.client.properties().hardware.max_cube_count;
        let mx = mx as usize;
        let y = groups.div_ceil(mx).max(1);
        assert!(y <= my as usize, "GpuSpace: {groups} cubes exceed the device's grid");
        CubeCount::Static(groups.div_ceil(y) as u32, y as u32, 1)
    }

    /// `y = K_loc u`, element by element (no shared-DoF sum), queued, in the
    /// [default layout](GpuSpace::default_variant).
    pub fn mlt_local(&self, u: &Handle, y: &Handle) {
        self.mlt_local_with(self.default_variant(), u, y);
    }

    /// [`GpuSpace::mlt_local`] in a given layout.
    pub fn mlt_local_with(&self, variant: Variant, u: &Handle, y: &Handle) {
        assert!(self.supports(variant), "{variant:?} needs 4, 5, 7 or 8 points");
        let (n, len) = (self.n, self.len());
        let ncoef = match self.physics {
            Physics::Elastic => 2,
            Physics::Acoustic => 1,
        };
        let geo = Self::arg(&self.geo, 21 * self.n_elem);
        let coef = Self::arg(&self.coef, ncoef * self.n_elem);
        let tab = Self::arg(&self.tab, n * n + 2 * n);
        let ne = self.n_elem as u32;
        let count = self.grid(self.n_elem);
        let (u, y) = (Self::arg(u, len), Self::arg(y, len));
        let hc = variant == Variant::LineHardCoded;
        let node_dim = CubeDim::new_1d((n * n * n) as u32);
        let line_dim = CubeDim::new_1d((n * n) as u32);
        unsafe {
            match (self.physics, variant) {
                (Physics::Elastic, Variant::NodeTable) => {
                    elastic::ku_node::launch_unchecked(&self.client, count, node_dim, u, y, geo, coef, tab, ne, n)
                }
                (Physics::Elastic, _) => {
                    elastic::ku_line::launch_unchecked(&self.client, count, line_dim, u, y, geo, coef, tab, ne, n, hc)
                }
                (Physics::Acoustic, Variant::NodeTable) => {
                    acoustic::ku_node::launch_unchecked(&self.client, count, node_dim, u, y, geo, coef, tab, ne, n)
                }
                (Physics::Acoustic, _) => {
                    acoustic::ku_line::launch_unchecked(&self.client, count, line_dim, u, y, geo, coef, tab, ne, n, hc)
                }
            }
        };
    }

    /// The leapfrog update from `ku = K_loc uⁿ`, queued, in the increment
    /// form ([`update`]): `w ← w − a·m⁻¹·Σ_copies ku + b·src`, then every
    /// copy of `u` receives `u + w` (`a = dt²`, `b = dt² g(tⁿ)`, `src` from
    /// [`GpuSpace::per_node`]). The state is `u` (stored vector, `uⁿ` →
    /// `uⁿ⁺¹`) and `w = uⁿ − uⁿ⁻¹` (one value per distinct node and
    /// component, [`GpuSpace::zeros_per_node`]; zero for `u′(0) = 0`).
    pub fn leapfrog_update(&self, ku: &Handle, u: &Handle, w: &Handle, a: f64, b: f64, src: &Handle) {
        let len = self.len();
        let (nu, nc) = (self.n_unique, self.components());
        unsafe {
            update::sum_update::launch_unchecked(
                &self.client,
                self.grid(nu.div_ceil(256)),
                CubeDim::new_1d(256),
                Self::arg(ku, len),
                Self::arg(u, len),
                Self::arg(w, nc * nu),
                Self::arg(&self.inv_mass, nu),
                Self::arg(src, nc * nu),
                Self::arg(&self.offs, nu + 1),
                Self::arg(&self.copies, self.n_copies),
                a as f32,
                b as f32,
                nu as u32,
                self.n * self.n * self.n,
                nc,
            )
        };
    }
}

/// A test and benchmark mesh: `[0, 1]³` in `nc³` hexahedra whose vertices
/// are moved by a smooth map (then frozen: straight edges, general Q1
/// elements, no deformation attached), labels 1, 2, 3 by element.
pub fn q1_test_cube(nc: usize) -> UnstructuredMesh {
    let warp = Diffeomorphism {
        inner_dim: 3,
        outer_dim: 3,
        params: vec![],
        diffeo: |_p, x, f| {
            f[0] = x[0] + 0.08 * x[2] * (std::f64::consts::PI * x[1]).sin();
            f[1] = x[1] + 0.06 * x[0] * x[2] * x[2];
            f[2] = x[2] + 0.05 * x[0] * x[1];
        },
        grad_diffeo: |_p, x, g| {
            let pi = std::f64::consts::PI;
            g.copy_from_slice(&[
                1.0,
                0.08 * x[2] * pi * (pi * x[1]).cos(),
                0.08 * (pi * x[1]).sin(),
                0.06 * x[2] * x[2],
                1.0,
                0.12 * x[0] * x[2],
                0.05 * x[1],
                0.05 * x[0],
                1.0,
            ]);
        },
        inner_deformation: None,
    };
    let mut mesh = Cube::new([0.0; 3], 1.0, 1.0, 1.0, nc, nc, nc, Some(warp), None).get_unstructured_mesh();
    mesh.apply_deformation();
    mesh.set_labels(|el, _| 1 + el % 3);
    mesh
}
