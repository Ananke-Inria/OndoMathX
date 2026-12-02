//! The two thread layouts of the element products, one element per cube
//! (workgroup), `n` GLL points per direction (a compile-time parameter):
//!
//! - **per node**: `n³` threads, thread = node `i + n·j + n²·k`. A 1D sweep is
//!   a row of `D` times a line of values, `D` read from shared memory (the
//!   table). Many small tasks.
//! - **per line**: `n²` threads, thread `t` owns the lines `(a, b) =
//!   (t % n, t / n)` of the three directions and applies whole 1D operators
//!   (`line_op`): from the table ([`crate::sweep_table`]) or hard-coded
//!   ([`crate::sweep_hc`]). Fewer, larger tasks, each value read once for `n`
//!   outputs; the only layout where constants can be hard-coded (in the node
//!   layout the threads of a group work on different rows of `D`).
//!
//! Which is faster depends on the shared memory per element: see
//! [`crate::Variant`] and the design record.

use cubecl::prelude::*;

use crate::sweep_hc::line_hc;
use crate::sweep_table::line_table;

/// Index of point `m` of line `(a, b)` in direction `dir` (0: x, 1: y, 2: z).
#[cube]
pub(crate) fn line_index(a: usize, b: usize, m: usize, #[comptime] dir: usize, #[comptime] n: usize) -> usize {
    if comptime![dir == 0] {
        m + n * a + n * n * b
    } else if comptime![dir == 1] {
        a + n * m + n * n * b
    } else {
        a + n * b + n * n * m
    }
}

/// The 1D operator (`D`, or `Dᵀ` if `transpose`) on one line, from the table
/// `t` or hard-coded (`hc`, 4, 5, 7 or 8 points).
#[cube]
pub(crate) fn line_op(
    t: &[f32],
    lin: &Array<f32>,
    out: &mut Array<f32>,
    #[comptime] n: usize,
    #[comptime] transpose: bool,
    #[comptime] hc: bool,
) {
    if comptime![hc] {
        line_hc(lin, out, n, transpose);
    } else {
        line_table(t, lin, out, n, transpose);
    }
}
