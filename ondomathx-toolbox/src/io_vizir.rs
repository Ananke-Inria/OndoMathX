//! Vizir high-order solutions (`HOSolAt…`, libMeshb `.sol` files): the file
//! format shared by the writers of `ondomathx-tetrix` and `ondomathx-sem`.
//!
//! A `.sol` file holds, per element of the matching `.mesh` section, the
//! solution at the element's nodes, whose reference positions are given
//! once (`HOSolAt<tag>NodesPositions`). Format (`Dimension 3`, the
//! dimension of the meshes `ondomathx-mesh` writes):
//!
//! ```text
//! MeshVersionFormatted 2
//! Dimension
//! 3
//! HOSolAt<tag>NodesPositions
//! <nloc>
//! <position of node 0> …                (one line per node)
//! HOSolAt<tag>
//! <n_elem>
//! <number of fields> <type of each field>
//! <degree> <nloc>
//! <values of element 0>                 (node by node, components inner)
//! …
//! End
//! ```
//!
//! The field types are libMeshb's: `1` scalar, `2` vector (3 values in
//! dimension 3), `3` symmetric matrix, `4` matrix. A solution of
//! `components` values per node is written as one scalar (`1 1`) for one
//! component, one vector (`1 2`, 2D vectors padded with `z = 0`) for two or
//! three, and `components` scalars (`C 1 1 … 1`) otherwise. Writing the
//! component count as the type (`1 3` for a 3D vector) made Vizir read a
//! symmetric matrix: 6 values per node, the data misaligned.
//!
//! [`write_sols`] writes the list of a time series (`.sols`), opened from
//! the directory of the files with `vizir4 -in <mesh> -sol <first> -sols
//! <name>.sols` (Utilities, Non Stationary Solutions; F9 / F10 step).
//!
//! The header is formatted once in [`HoSolution::new`] /
//! [`HoSolution::with_encoding`]; each [`HoSolution::write`] formats the
//! rows, in parallel. [`Encoding::Ascii`] (`.sol`): numbers in their
//! shortest exact form (`{}`). [`Encoding::Binary`] (`.solb`, the extension
//! Vizir reads as binary): libMeshb's binary format, version 3 (as Vizir
//! writes its own files), little-endian:
//!
//! ```text
//! i32 1 (byte order), i32 3 (version: f64 reals, i32 counts, i64 positions)
//! i32 3 (Dimension)          i64 next   i32 3
//! i32 <positions keyword>    i64 next   i32 nloc   nloc × (2 to 4) f64
//! i32 <solution keyword>     i64 next   i32 n_elem   i32 n_fields   n_fields × i32 type
//!                                       i32 degree   i32 nloc   n_elem × nloc × values f64
//! i32 54 (End)               i64 0
//! ```
//!
//! `next` is the absolute byte offset of the following keyword. The keyword
//! codes are libMeshb's (`libmeshb8.h`), for the element types the crates
//! write: see [`binary_codes`].

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

use rayon::prelude::*;

pub use crate::io_vtk::Encoding;

/// libMeshb's keyword codes `(HOSolAt<tag>, HOSolAt<tag>NodesPositions)`
/// of a tag (`libmeshb8.h`; 107 and 113 checked on a file written by
/// Vizir), `None` for a tag without a binary writer here.
pub fn binary_codes(tag: &str) -> Option<(i32, i32)> {
    match tag {
        "TrianglesP1" => Some((107, 167)),
        "QuadrilateralsQ1" => Some((110, 171)),
        "QuadrilateralsQ2" => Some((111, 172)),
        "TetrahedraP1" => Some((113, 175)),
        "HexahedraQ1" => Some((122, 187)),
        "HexahedraQ2" => Some((123, 188)),
        _ => None,
    }
}

/// libMeshb's keyword codes of `Dimension` and `End`.
const GMF_DIMENSION: i32 = 3;
const GMF_END: i32 = 54;

/// A count as libMeshb's version-3 `i32`.
fn count(n: usize) -> i32 {
    i32::try_from(n).expect("libMeshb version 3: a count above 2³¹ − 1")
}

/// A `HOSolAt<tag>` layout: element type, degree, node positions, number of
/// elements.
pub struct HoSolution {
    /// ASCII: everything up to the solution's line count. Binary: the bytes
    /// up to the solution keyword (byte order, version, Dimension, node
    /// positions), whose length is the solution keyword's offset.
    header: Vec<u8>,
    tag: String,
    degree: usize,
    nloc: usize,
    n_elem: usize,
    encoding: Encoding,
    /// The solution keyword's code (binary).
    code: i32,
}

impl HoSolution {
    /// The ASCII layout of tag `tag` (e.g. `TetrahedraP1`,
    /// `QuadrilateralsQ2`, `HexahedraQ1`), polynomial degree `degree`,
    /// `positions[node]` the reference (or barycentric) coordinates of each
    /// node, `n_elem` rows. See [`HoSolution::with_encoding`] for `.solb`.
    pub fn new(tag: &str, degree: usize, positions: &[Vec<f64>], n_elem: usize) -> Self {
        Self::with_encoding(Encoding::Ascii, tag, degree, positions, n_elem)
    }

    /// The layout of [`HoSolution::new`], its files written with
    /// `encoding`. Panics in binary for a tag without codes
    /// ([`binary_codes`]).
    pub fn with_encoding(encoding: Encoding, tag: &str, degree: usize, positions: &[Vec<f64>], n_elem: usize) -> Self {
        let nloc = positions.len();
        let mut header = Vec::new();
        let mut code = 0;
        match encoding {
            Encoding::Ascii => {
                write!(header, "MeshVersionFormatted 2\nDimension\n3\nHOSolAt{tag}NodesPositions\n{nloc}\n").unwrap();
                for p in positions {
                    for x in p {
                        write!(header, "{x} ").unwrap();
                    }
                    header.push(b'\n');
                }
                write!(header, "HOSolAt{tag}\n{n_elem}\n").unwrap();
            }
            Encoding::Binary => {
                let (sol, pos) = binary_codes(tag).unwrap_or_else(|| panic!("no libMeshb binary codes for HOSolAt{tag}"));
                code = sol;
                let reals = positions.first().map_or(0, Vec::len);
                assert!(positions.iter().all(|p| p.len() == reals), "node positions of different lengths");
                // Byte order, version; Dimension (24 bytes from the start).
                for v in [1, 3, GMF_DIMENSION] {
                    header.extend(v.to_le_bytes());
                }
                header.extend(24i64.to_le_bytes());
                header.extend(3i32.to_le_bytes());
                // The node positions, then the offset of the solution keyword.
                let next = header.len() + 4 + 8 + 4 + 8 * reals * nloc;
                header.extend(pos.to_le_bytes());
                header.extend((next as i64).to_le_bytes());
                header.extend(count(nloc).to_le_bytes());
                positions.iter().flatten().for_each(|x| header.extend(x.to_le_bytes()));
                assert_eq!(header.len(), next);
                count(n_elem);
            }
        }
        HoSolution {
            header,
            tag: tag.to_string(),
            degree,
            nloc,
            n_elem,
            encoding,
            code,
        }
    }

    /// The encoding of the files.
    pub fn encoding(&self) -> Encoding {
        self.encoding
    }

    /// The element tag.
    pub fn tag(&self) -> &str {
        &self.tag
    }

    /// Writes a `components`-component solution to the file `path`:
    /// `value(row, node, comp)`, `row` in the order of the `.mesh` section.
    pub fn write(
        &self,
        path: impl AsRef<Path>,
        components: usize,
        value: impl Fn(usize, usize, usize) -> f64 + Sync,
    ) -> io::Result<()> {
        let mut w = BufWriter::new(File::create(path)?);
        self.write_to(&mut w, components, value)?;
        w.flush()
    }

    /// Writes a `components`-component solution to `w` (see [`HoSolution::write`]).
    pub fn write_to(
        &self,
        w: &mut impl Write,
        components: usize,
        value: impl Fn(usize, usize, usize) -> f64 + Sync,
    ) -> io::Result<()> {
        assert!(components > 0, "no component");
        // A vector (2 or 3 components) is written with 3 values, the 2D ones
        // padded with 0 (the files are in dimension 3). Field types: 1
        // scalar, 2 vector.
        let (written, types): (usize, Vec<i32>) = match components {
            1 => (1, vec![1]),
            2 | 3 => (3, vec![2]),
            c => (c, vec![1; c]),
        };
        let binary = self.encoding == Encoding::Binary;
        let rows: Vec<Vec<u8>> = (0..self.n_elem)
            .into_par_iter()
            .map(|r| {
                let mut b = Vec::with_capacity(self.nloc * written * if binary { 8 } else { 24 });
                for node in 0..self.nloc {
                    for c in 0..written {
                        let v = if c < components { value(r, node, c) } else { 0.0 };
                        if binary {
                            b.extend(v.to_le_bytes());
                        } else {
                            write!(b, "{v} ").unwrap();
                        }
                    }
                }
                if !binary {
                    b.push(b'\n');
                }
                b
            })
            .collect();
        w.write_all(&self.header)?;
        if binary {
            // The solution keyword, then End at the offset `end`.
            let head = 4 + 8 + 4 + 4 + 4 * types.len() + 4 + 4;
            let end = self.header.len() + head + 8 * self.n_elem * self.nloc * written;
            let mut b = Vec::with_capacity(head);
            b.extend(self.code.to_le_bytes());
            b.extend((end as i64).to_le_bytes());
            b.extend(count(self.n_elem).to_le_bytes());
            b.extend(count(types.len()).to_le_bytes());
            types.iter().for_each(|t| b.extend(t.to_le_bytes()));
            b.extend(count(self.degree).to_le_bytes());
            b.extend(count(self.nloc).to_le_bytes());
            w.write_all(&b)?;
            for r in &rows {
                w.write_all(r)?;
            }
            w.write_all(&GMF_END.to_le_bytes())?;
            w.write_all(&0i64.to_le_bytes())
        } else {
            let types: Vec<String> = types.iter().map(i32::to_string).collect();
            writeln!(w, "{} {}", types.len(), types.join(" "))?;
            writeln!(w, "{} {}", self.degree, self.nloc)?;
            for r in &rows {
                w.write_all(r)?;
            }
            w.write_all(b"End\n")
        }
    }
}

/// Writes the list of the solution files of a time series (one path per
/// line, written as given), to open with `vizir4 -in <mesh> -sols <path>`.
/// Vizir resolves a relative path against its working directory, not the
/// directory of the `.sols` file: with bare file names, launch it from the
/// directory of the files. `-sols` does not open the first file; give it
/// with `-sol`.
pub fn write_sols(path: impl AsRef<Path>, files: &[impl AsRef<str>]) -> io::Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    for f in files {
        writeln!(w, "{}", f.as_ref())?;
    }
    w.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_small_solution() {
        let pos = vec![vec![0.0, 0.0], vec![1.0, 0.0]];
        let sol = HoSolution::new("EdgesP1", 1, &pos, 2);
        let mut out = Vec::new();
        sol.write_to(&mut out, 2, |r, n, c| (100 * r + 10 * n + c) as f64).unwrap();
        let expected = "MeshVersionFormatted 2\nDimension\n3\nHOSolAtEdgesP1NodesPositions\n2\n0 0 \n1 0 \n\
            HOSolAtEdgesP1\n2\n1 2\n1 2\n0 1 0 10 11 0 \n100 101 0 110 111 0 \nEnd\n";
        assert_eq!(String::from_utf8(out).unwrap(), expected);
        assert_eq!(sol.tag(), "EdgesP1");
    }

    /// The libMeshb field types: a scalar, a vector (3 values), and any
    /// other count as that many scalars.
    #[test]
    fn field_types_by_component_count() {
        let sol = HoSolution::new("EdgesP1", 1, &[vec![0.0], vec![1.0]], 1);
        let types = |c: usize| {
            let mut out = Vec::new();
            sol.write_to(&mut out, c, |_, n, k| (10 * n + k) as f64).unwrap();
            let text = String::from_utf8(out).unwrap();
            let lines: Vec<String> = text.lines().map(String::from).collect();
            let i = lines.iter().position(|l| l == "HOSolAtEdgesP1").unwrap();
            (lines[i + 2].clone(), lines[i + 4].clone())
        };
        assert_eq!(types(1), ("1 1".into(), "0 10 ".into()));
        assert_eq!(types(3), ("1 2".into(), "0 1 2 10 11 12 ".into()));
        assert_eq!(types(4), ("4 1 1 1 1".into(), "0 1 2 3 10 11 12 13 ".into()));
    }

    /// A binary `.solb` read back by its layout: byte order and version,
    /// Dimension, the node positions, the solution keyword (field types,
    /// degree, node count, the values), End; every `next` is the offset of
    /// the following keyword.
    #[test]
    fn a_small_binary_solution() {
        let pos = vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0], vec![0.0, 0.0, 1.0, 0.0], vec![0.0, 0.0, 0.0, 1.0]];
        let sol = HoSolution::with_encoding(Encoding::Binary, "TetrahedraP1", 1, &pos, 2);
        assert_eq!(sol.encoding(), Encoding::Binary);
        let mut out = Vec::new();
        sol.write_to(&mut out, 2, |r, n, c| (100 * r + 10 * n + c) as f64).unwrap();

        let mut at = 0;
        let mut i32_ = || {
            let v = i32::from_le_bytes(out[at..at + 4].try_into().unwrap());
            at += 4;
            v
        };
        assert_eq!([i32_(), i32_(), i32_()], [1, 3, 3]);
        let i64_at = |at: usize| i64::from_le_bytes(out[at..at + 8].try_into().unwrap()) as usize;
        let f64_at = |at: usize| f64::from_le_bytes(out[at..at + 8].try_into().unwrap());
        assert_eq!(i64_at(12), 24);
        let int = |at: usize| i32::from_le_bytes(out[at..at + 4].try_into().unwrap());
        assert_eq!(int(20), 3, "dimension");
        // Node positions at 24: code, next, count, 4 × 4 reals.
        assert_eq!(int(24), 175);
        let solution = i64_at(28);
        assert_eq!(solution, 24 + 16 + 16 * 8);
        assert_eq!(int(36), 4);
        let reals: Vec<f64> = (0..16).map(|k| f64_at(40 + 8 * k)).collect();
        assert_eq!(reals, pos.concat());
        // The solution: one vector field (type 2), degree 1, 4 nodes, 3 values per node.
        assert_eq!(int(solution), 113);
        let end = i64_at(solution + 4);
        assert_eq!([int(solution + 12), int(solution + 16), int(solution + 20)], [2, 1, 2]);
        assert_eq!([int(solution + 24), int(solution + 28)], [1, 4]);
        let data = solution + 32;
        assert_eq!(end, data + 2 * 4 * 3 * 8);
        let values: Vec<f64> = (0..24).map(|k| f64_at(data + 8 * k)).collect();
        let expected: Vec<f64> = (0..2)
            .flat_map(|r| (0..4).flat_map(move |n| [(100 * r + 10 * n) as f64, (100 * r + 10 * n + 1) as f64, 0.0]))
            .collect();
        assert_eq!(values, expected);
        assert_eq!([int(end), i64_at(end + 4) as i32], [54, 0]);
        assert_eq!(out.len(), end + 12);
    }

    /// An element type without binary codes is refused in binary only.
    #[test]
    #[should_panic(expected = "no libMeshb binary codes for HOSolAtEdgesP1")]
    fn binary_needs_known_codes() {
        HoSolution::new("EdgesP1", 1, &[vec![0.0, 1.0]], 1);
        HoSolution::with_encoding(Encoding::Binary, "EdgesP1", 1, &[vec![0.0, 1.0]], 1);
    }

    #[test]
    fn a_sols_list() {
        let path = std::env::temp_dir().join(format!("toolbox-sols-{}.sols", std::process::id()));
        write_sols(&path, &["a.00000.sol", "a.00001.sol"]).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "a.00000.sol\na.00001.sol\n");
        std::fs::remove_file(&path).unwrap();
    }
}
