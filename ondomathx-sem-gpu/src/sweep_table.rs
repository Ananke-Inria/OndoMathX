//! Generic 1D sweeps from a table: `D[i][j] = ℓ'_j(ξ_i)` (`n × n`, row-major)
//! read from memory, for any number of points `n` (a compile-time
//! parameter: the loops are unrolled). The counterpart of
//! [`crate::sweep_hc`], which inlines the constants of 4, 5, 7 and 8 points.

use cubecl::prelude::*;

/// `out[i] = Σ_j D[i][j] u[j]`, or the transpose `out[j] = Σ_i D[i][j] u[i]`,
/// on one line of `n` nodes.
#[cube]
pub fn line_table(d: &[f32], u: &Array<f32>, out: &mut Array<f32>, #[comptime] n: usize, #[comptime] transpose: bool) {
    #[unroll]
    for i in 0..n {
        let mut acc = 0.0f32;
        #[unroll]
        for j in 0..n {
            if comptime![transpose] {
                acc += d[j * n + i] * u[j];
            } else {
                acc += d[i * n + j] * u[j];
            }
        }
        out[i] = acc;
    }
}
