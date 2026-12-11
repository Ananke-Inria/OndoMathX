//! GPU (f32) against CPU (f64, `ondomathx-sem`, 10 threads) on general Q1
//! hexahedra ([`ondomathx_sem_gpu::q1_test_cube`], coefficients by label):
//! the element product in each layout, then the full leapfrog step to T = 1
//! in the default layout, with the difference to the CPU run.
//!
//! ```text
//! cargo run --release --example bench [-- physics cells_per_side order]
//! ```
//! `physics` is `elastic` (default) or `acoustic`; 20 cells per side and order
//! 4 by default; orders 3, 4, 6, 7. Time it on mains power: on battery, macOS
//! low-power mode halves the CPU.
use std::time::Instant;

use ondomathx_sem::kernels::{AcousticStiffness, IsotropicElastic};
use ondomathx_sem::{Iso3, Numbering, PointKernel, Space};
use ondomathx_sem_gpu::{q1_test_cube, GpuSpace, Variant};
use ondomathx_toolbox::field::{Constant, PerLabel};
use ondomathx_toolbox::signals::{bump, ricker};
use ondomathx_toolbox::lal;

const LAMBDA: [(usize, f64); 3] = [(1, 2.0), (2, 4.0), (3, 1.5)];
const MU: [(usize, f64); 3] = [(1, 1.0), (2, 0.5), (3, 2.0)];
const RHO: [(usize, f64); 3] = [(1, 1.0), (2, 2.5), (3, 0.6)];

fn value(t: &[(usize, f64); 3], label: usize) -> f64 {
    t.iter().find(|p| p.0 == label).unwrap().1
}

fn rel(a: &[f64], b: &[f64]) -> f64 {
    let num: f64 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let den: f64 = b.iter().map(|y| y * y).sum();
    (num / den).sqrt()
}

/// Best of 5 of `f` repeated `reps` times, per repetition.
fn best(reps: usize, mut f: impl FnMut()) -> f64 {
    f();
    let mut b = f64::INFINITY;
    for _ in 0..5 {
        let t = Instant::now();
        for _ in 0..reps {
            f();
        }
        b = b.min(t.elapsed().as_secs_f64() / reps as f64);
    }
    b
}

fn bench<const N: usize, const C: usize>(space: &Space<3, Iso3<N>>, k: &impl PointKernel<3, C>, gpu: &GpuSpace) {
    let u = space.sample::<C>(|x| core::array::from_fn(|c| ((c + 1) as f64 * x[0] + 0.3).sin() * x[1] + x[2] * x[2]));
    let mut v = vec![0.0; u.len()];
    let t_cpu = best(20, || space.mlt_dg::<C>(k, &u, &mut v, 1.0));
    println!("K·u  CPU f64: {:.3} ms", 1e3 * t_cpu);
    let (hu, hy) = (gpu.upload(&u), gpu.zeros());
    for variant in Variant::ALL.into_iter().filter(|&v| gpu.supports(v)) {
        gpu.mlt_local_with(variant, &hu, &hy);
        gpu.sync();
        let err = rel(&gpu.download(&hy), &v);
        // 100 products queued, then one wait: the GPU time per product.
        let t = best(1, || {
            for _ in 0..100 {
                gpu.mlt_local_with(variant, &hu, &hy);
            }
            gpu.sync();
        }) / 100.0;
        let mark = if variant == gpu.default_variant() { " (default)" } else { "" };
        println!("K·u  GPU {variant:?}{mark}: {:.3} ms ({:.1}× CPU), error {err:.1e}", 1e3 * t, t_cpu / t);
    }

    let density = Constant(1.0);
    let inv = space.inverse_mass(&density);
    let inv_diag = inv.diagonal().unwrap();
    let m_dg = space.mass_dg(&density); // the mass per node copy, for ⟨·, ·⟩_M
    let eig = lal::power_iteration(
        |y| inv.apply::<C>(y),                     // y ← M⁻¹ y
        |x, y| space.mlt_assembled::<C>(k, x, y),  // y ← K x
        |a, b| space.mass_inner::<C>(&m_dg, a, b), // ⟨a, b⟩_M
        space.start_vector::<C>(),
        1e-3,
        5000,
    );
    let dt = 0.95 * 2.0 / eig.lambda.sqrt();
    let steps = (1.0 / dt).ceil() as usize;
    let mut source = space.load_dg::<C>(|x| {
        let mut s = [0.0; C];
        s[0] = bump(x, [0.5, 0.5, 0.5], 0.1, 1.0);
        s
    });
    space.sum_shared::<C>(&mut source);
    inv.apply::<C>(&mut source);
    let (mut up, mut un, mut kv) = (vec![0.0; u.len()], vec![0.0; u.len()], vec![0.0; u.len()]);
    let t0 = Instant::now();
    for step in 0..steps {
        let g = ricker(step as f64 * dt, 7.0, 0.2);
        space.mlt_assembled::<C>(k, &un, &mut kv);
        space.axpby_diag::<C>(2.0, &un, -1.0, &mut up, -dt * dt, inv_diag, &kv, Some((dt * dt * g, &source)));
        std::mem::swap(&mut up, &mut un);
    }
    let t_cpu = t0.elapsed().as_secs_f64();
    println!("step CPU f64: {steps} steps in {t_cpu:.3} s ({:.3} ms/step)", 1e3 * t_cpu / steps as f64);
    let src = gpu.per_node(&source);
    let (hu, hw, hk) = (gpu.zeros(), gpu.zeros_per_node(), gpu.zeros());
    gpu.sync();
    let t0 = Instant::now();
    for step in 0..steps {
        let g = ricker(step as f64 * dt, 7.0, 0.2);
        gpu.mlt_local(&hu, &hk);
        gpu.leapfrog_update(&hk, &hu, &hw, dt * dt, dt * dt * g, &src);
    }
    gpu.sync();
    let t = t0.elapsed().as_secs_f64();
    println!(
        "step GPU {:?}: {t:.3} s ({:.3} ms/step, {:.1}× CPU), u(T) vs CPU {:.1e}",
        gpu.default_variant(),
        1e3 * t / steps as f64,
        t_cpu / t,
        rel(&gpu.download(&hu), &un)
    );
}

fn run<const N: usize>(physics: &str, nc: usize) {
    let mesh = q1_test_cube(nc);
    let space = Space::<3, Iso3<N>>::new(&mesh, Numbering::Continuous);
    let inv = space.inverse_mass(&Constant(1.0));
    let label = |e: usize| space.get_label(e);
    match physics {
        "elastic" => {
            let k = IsotropicElastic { lambda: PerLabel::from_pairs(&LAMBDA), mu: PerLabel::from_pairs(&MU) };
            let gpu = GpuSpace::elastic(&space, |e| (value(&LAMBDA, label(e)), value(&MU, label(e))), inv.diagonal().unwrap());
            println!("elastic, {nc}³ Q1, order {}: {} dofs; GPU {:?}", N - 1, 3 * space.num_dofs(), gpu.client().name());
            bench(&space, &k, &gpu);
        }
        "acoustic" => {
            let k = AcousticStiffness { rho: PerLabel::from_pairs(&RHO) };
            let gpu = GpuSpace::acoustic(&space, |e| value(&RHO, label(e)), inv.diagonal().unwrap());
            println!("acoustic, {nc}³ Q1, order {}: {} dofs; GPU {:?}", N - 1, space.num_dofs(), gpu.client().name());
            bench(&space, &k, &gpu);
        }
        p => panic!("physics {p}: elastic or acoustic"),
    }
}

fn main() {
    rayon::ThreadPoolBuilder::new().num_threads(10).build_global().unwrap();
    let mut args = std::env::args().skip(1);
    let physics = args.next().unwrap_or_else(|| "elastic".into());
    let nc: usize = args.next().map_or(20, |s| s.parse().unwrap());
    match args.next().map_or(4, |s| s.parse::<usize>().unwrap()) {
        3 => run::<4>(&physics, nc),
        4 => run::<5>(&physics, nc),
        6 => run::<7>(&physics, nc),
        7 => run::<8>(&physics, nc),
        o => panic!("order {o}: 3, 4, 6 or 7"),
    }
}
