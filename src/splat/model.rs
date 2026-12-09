//! A fitted splat model: low-degree harmonics for the global shape plus splats for the rest.
//!
//! File layout (little-endian): the magic `MOONSPL1`, the splat count as u32, then per splat
//! five f64 (colatitude, east longitude, σ, amplitude, halo amplitude; angles in radians,
//! heights in metres), then the base coefficients in the [`Coeffs::save`] format.

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use super::{Lattice, Splat, params, render, unit};
use crate::coeffs::Coeffs;
use crate::grid::Grid;
use crate::synthesis::{self, Evaluator};

/// Magic bytes at the start of a splat model file.
const MAGIC: &[u8; 8] = b"MOONSPL1";

/// Numbers stored per splat.
const FIELDS: usize = 5;

/// Radius model `r = base(φ, λ) + Σ splats`, in metres.
#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    /// Spherical-harmonic expansion of the global shape (radius, not height).
    pub base: Coeffs,
    /// Splats on top of the base, heights in metres.
    pub splats: Vec<Splat>,
}

impl Model {
    /// Whether any splat has a halo, which makes every splat cost one number more.
    #[must_use]
    pub fn has_halo(&self) -> bool {
        self.splats.iter().any(|s| s.halo != 0.0)
    }

    /// Numbers the model costs: base coefficients plus [`params`] per splat.
    #[must_use]
    pub fn params(&self) -> usize {
        (self.base.lmax + 1).pow(2) + params(self.has_halo()) * self.splats.len()
    }

    /// Radius on a pixel-registered `rows × cols` grid, metres.
    #[must_use]
    pub fn grid(&self, rows: usize, cols: usize) -> Grid {
        let mut out = synthesis::grid(&self.base, rows, cols);
        let bumps = render(&self.splats, &Lattice::new(rows, cols));
        for (r, b) in out.data.iter_mut().zip(&bumps.data) {
            *r += b;
        }

        out
    }

    /// Height in metres above the reference sphere at `lat`/east `lon` in degrees.
    ///
    /// Costs O(base L²) plus one test per splat; fine for a readout, not for grids.
    #[must_use]
    pub fn height(&self, lat: f64, lon: f64) -> f64 {
        let x = unit((90.0 - lat).to_radians(), lon.to_radians());
        let bumps: f64 = self.splats.iter().map(|s| s.value(x)).sum();

        Evaluator::new(self.base.clone()).height(lat, lon) + bumps
    }

    /// Writes the model to `path`.
    ///
    /// # Errors
    ///
    /// Returns any I/O error from creating or writing `path`.
    pub fn save(&self, path: &Path) -> io::Result<()> {
        let mut w = BufWriter::new(File::create(path)?);
        w.write_all(MAGIC)?;
        let count = u32::try_from(self.splats.len()).map_err(io::Error::other)?;
        w.write_all(&count.to_le_bytes())?;
        for s in &self.splats {
            let (colatitude, longitude) = s.position();
            for v in [colatitude, longitude, s.sigma, s.amplitude, s.halo] {
                w.write_all(&v.to_le_bytes())?;
            }
        }

        w.write_all(&self.base.to_bytes())?;

        w.flush()
    }

    /// Reads a model written by [`Self::save`].
    ///
    /// # Errors
    ///
    /// Returns any I/O error from reading `path`, or `InvalidData` as [`Self::from_bytes`].
    pub fn load(path: &Path) -> io::Result<Self> {
        let mut bytes = Vec::new();
        BufReader::new(File::open(path)?).read_to_end(&mut bytes)?;

        Self::from_bytes(&bytes)
    }

    /// Parses the contents of a model file.
    ///
    /// # Errors
    ///
    /// Returns `InvalidData` if the magic is wrong or the file is shorter than its header
    /// says, or the base coefficients fail to parse.
    pub fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        let invalid = |what: &str| io::Error::new(io::ErrorKind::InvalidData, what.to_owned());
        let rest = bytes
            .strip_prefix(MAGIC)
            .ok_or_else(|| invalid("not a splat model"))?;
        let (count, rest) = rest
            .split_first_chunk::<4>()
            .ok_or_else(|| invalid("truncated header"))?;
        let count = usize::try_from(u32::from_le_bytes(*count)).map_err(io::Error::other)?;
        let (body, base) = rest
            .split_at_checked(count * FIELDS * 8)
            .ok_or_else(|| invalid("truncated splats"))?;

        let values: Vec<f64> = body
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| f64::from_le_bytes(*b))
            .collect();
        let splats = values
            .as_chunks::<FIELDS>()
            .0
            .iter()
            .map(|&[colatitude, longitude, sigma, amplitude, halo]| Splat {
                halo,
                ..Splat::at(colatitude, longitude, sigma, amplitude)
            })
            .collect();

        Ok(Self {
            base: Coeffs::from_bytes(base)?,
            splats,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_through_bytes() {
        let mut base = Coeffs::zeros(3);
        base.set(0, 0, crate::REFERENCE_RADIUS, 0.0);
        base.set(2, 1, 12.5, -3.0);
        let model = Model {
            base,
            splats: vec![
                Splat::at(1.0, 2.0, 0.01, 300.0),
                Splat {
                    halo: 40.0,
                    ..Splat::at(2.0, -1.0, 0.02, -150.0)
                },
            ],
        };

        let path = std::env::temp_dir().join(format!("moonfft-splat-{}.bin", std::process::id()));
        model.save(&path).expect("model saves");
        let loaded = Model::load(&path).expect("model loads");
        std::fs::remove_file(&path).expect("temporary file removes");

        assert_eq!(loaded.base, model.base);
        for (a, b) in loaded.splats.iter().zip(&model.splats) {
            let close = a
                .centre
                .iter()
                .zip(b.centre)
                .all(|(x, y)| (x - y).abs() < 1e-12);
            // Stored verbatim as f64 bits, so equality is exact.
            assert!(close);
            assert_eq!(
                (a.sigma.to_bits(), a.amplitude.to_bits(), a.halo.to_bits()),
                (b.sigma.to_bits(), b.amplitude.to_bits(), b.halo.to_bits())
            );
        }

        assert_eq!(loaded.params(), 16 + 2 * 5);
    }
}
