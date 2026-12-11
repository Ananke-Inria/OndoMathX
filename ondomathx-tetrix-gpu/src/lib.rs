//! f32 GPU kernels (CubeCL) for `ondomathx-tetrix`: the element product of
//! the P2⁺ space (15-node tetrahedra, acoustics `∫ c ∇u·∇v`, `c` constant by
//! element) and the leapfrog update.
//!
//! TetriX does the setup in f64 (mesh, numbering, mass, source, time step)
//! and stays the reference; [`GpuP2Plus`] uploads, once, what the kernels
//! need, all from TetriX's public API: per element the 6 components of
//! `c·J·G⁻¹G⁻ᵀ` (straight tetrahedra: one matrix per element, from
//! `grad_def`), the copies of each DoF (`dg_map`), the inverse lumped mass
//! per DoF. The element stiffness itself is generated from TetriX's element
//! functions ([`p2_plus_kernel`]), in two forms ([`Variant`]).

pub mod element;
pub mod p2_plus_kernel;
pub mod update;

use cubecl::client::Client;
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::Device;
use ondomathx_tetrix::space::p2_plus::P2PlusSpace;

/// Local DoFs of a P2⁺ element.
const NLOC: usize = 15;
/// Elements per cube of the element kernel.
const ELEMENTS_PER_CUBE: usize = 64;

/// The form of the element stiffness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    /// `K(A) = Σ_c a_c K_c` formed in registers (about 945 multiply-adds).
    Dense,
    /// TetriX's factorised chain (about 500 multiply-adds).
    Factorised,
}

impl Variant {
    pub const ALL: [Variant; 2] = [Variant::Dense, Variant::Factorised];
}

/// The GPU data of a P2⁺ space (acoustics, one component).
pub struct GpuP2Plus {
    client: Client,
    n_elem: usize,
    n_dof: usize,
    n_copies: usize,
    amat: Handle,
    offs: Handle,
    copies: Handle,
    inv_mass: Handle,
}

impl GpuP2Plus {
    /// Uploads the data of `space` for the default device. `coef(e)` = the
    /// coefficient `c` of element `e` (the operator is `∫ c ∇u·∇v`);
    /// `mass` = the assembled lumped mass, one value per DoF
    /// (`P2PlusSpace::assemble_mass`).
    pub fn new(space: &P2PlusSpace, coef: impl Fn(usize) -> f64, mass: &[f64]) -> Self {
        let n_elem = space.num_elements();
        let n_dof = space.num_dofs();
        assert_eq!(mass.len(), n_dof, "mass length");
        // c·J·G⁻¹G⁻ᵀ per element, in f64, as TetriX (`sym_grad_def_origin`).
        let mut amat = Vec::with_capacity(6 * n_elem);
        for e in 0..n_elem {
            let g = space.grad_def(e);
            let j = g.determinant();
            let gi = g.try_inverse().expect("singular element");
            let a = coef(e) * j * gi * gi.transpose();
            amat.extend([a[(0, 0)], a[(1, 1)], a[(2, 2)], a[(0, 1)], a[(0, 2)], a[(1, 2)]].map(|v| v as f32));
        }
        // Copies of each DoF (stored indices `e·15 + i_loc`).
        let map = space.dg_map();
        let mut offs = Vec::with_capacity(n_dof + 1);
        let mut copies = Vec::with_capacity(space.num_dg_dofs());
        offs.push(0u32);
        for g in 0..n_dof {
            copies.extend_from_slice(map.glob2dg(g));
            offs.push(copies.len() as u32);
        }
        let inv: Vec<f32> = mass.iter().map(|m| (1.0 / m) as f32).collect();
        let client = Device::default().client();
        let up = |v: &[f32]| client.create_from_slice(f32::as_bytes(v));
        let (amat, inv_mass) = (up(&amat), up(&inv));
        let n_copies = copies.len();
        let offs = client.create_from_slice(u32::as_bytes(&offs));
        let copies = client.create_from_slice(u32::as_bytes(&copies));
        GpuP2Plus { client, n_elem, n_dof, n_copies, amat, offs, copies, inv_mass }
    }

    /// The compute client (device name, synchronisation).
    pub fn client(&self) -> &Client {
        &self.client
    }

    /// Values of a stored vector, `15 · n_elem`.
    pub fn len(&self) -> usize {
        NLOC * self.n_elem
    }

    /// Whether the space has no element.
    pub fn is_empty(&self) -> bool {
        self.n_elem == 0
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

    /// Zeros, one value per DoF (the increment `w` of
    /// [`GpuP2Plus::leapfrog_update`]).
    pub fn zeros_per_dof(&self) -> Handle {
        self.per_dof(&vec![0.0; self.n_dof])
    }

    /// One value per DoF (e.g. a source), f64 → f32.
    pub fn per_dof(&self, v: &[f64]) -> Handle {
        assert_eq!(v.len(), self.n_dof, "per-DoF vector length");
        let w: Vec<f32> = v.iter().map(|&x| x as f32).collect();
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
    /// (65 535 on Metal/wgpu); the kernels use the linear position. (Common
    /// with `ondomathx-sem-gpu`, to move to the toolbox.)
    fn grid(&self, groups: usize) -> CubeCount {
        let (mx, my, _) = self.client.properties().hardware.max_cube_count;
        let y = groups.div_ceil(mx as usize).max(1);
        assert!(y <= my as usize, "{groups} cubes exceed the device's grid");
        CubeCount::Static(groups.div_ceil(y) as u32, y as u32, 1)
    }

    /// `y = K_loc u`, element by element (no shared-DoF sum), queued, in the
    /// factorised form (TetriX's).
    pub fn mlt_local(&self, u: &Handle, y: &Handle) {
        self.mlt_local_with(Variant::Factorised, u, y);
    }

    /// [`GpuP2Plus::mlt_local`] in a given form.
    pub fn mlt_local_with(&self, variant: Variant, u: &Handle, y: &Handle) {
        let len = self.len();
        unsafe {
            element::ku_element::launch_unchecked(
                &self.client,
                self.grid(self.n_elem.div_ceil(ELEMENTS_PER_CUBE)),
                CubeDim::new_1d(ELEMENTS_PER_CUBE as u32),
                Self::arg(u, len),
                Self::arg(y, len),
                Self::arg(&self.amat, 6 * self.n_elem),
                self.n_elem as u32,
                ELEMENTS_PER_CUBE,
                variant == Variant::Factorised,
            )
        };
    }

    /// The leapfrog update from `ku = K_loc uⁿ`, queued, in the increment
    /// form ([`update`]): `w ← w − a·m⁻¹·Σ_copies ku + b·src`, then every
    /// copy of `u` receives `u + w` (`a = dt²`, `b = dt² g(tⁿ)`, `src` from
    /// [`GpuP2Plus::per_dof`]). The state is `u` (stored vector, `uⁿ` →
    /// `uⁿ⁺¹`) and `w = uⁿ − uⁿ⁻¹` (one value per DoF,
    /// [`GpuP2Plus::zeros_per_dof`]; zero for `u′(0) = 0`).
    pub fn leapfrog_update(&self, ku: &Handle, u: &Handle, w: &Handle, a: f64, b: f64, src: &Handle) {
        let len = self.len();
        let nd = self.n_dof;
        unsafe {
            update::sum_update::launch_unchecked(
                &self.client,
                self.grid(nd.div_ceil(256)),
                CubeDim::new_1d(256),
                Self::arg(ku, len),
                Self::arg(u, len),
                Self::arg(w, nd),
                Self::arg(&self.inv_mass, nd),
                Self::arg(src, nd),
                Self::arg(&self.offs, nd + 1),
                Self::arg(&self.copies, self.n_copies),
                a as f32,
                b as f32,
                nd as u32,
            )
        };
    }
}
