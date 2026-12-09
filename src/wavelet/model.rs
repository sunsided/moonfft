//! A k-term wavelet model: low-degree harmonics for the global shape plus the kept wavelet
//! coefficients of what they leave.
//!
//! File layout (little-endian): the magic `MOONWAV1`, the wavelet (u8: 0 Haar, 1 CDF 9/7),
//! the level count (u8), the grid rows and columns (u32 each), the kept count (u32), then
//! per kept coefficient its index into the transformed grid (u32) and value (f64, metres),
//! then the base coefficients in the [`Coeffs::save`] format.

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use super::Wavelet;
use crate::coeffs::Coeffs;
use crate::grid::Grid;
use crate::synthesis::{self, Evaluator};

/// Magic bytes at the start of a wavelet model file.
const MAGIC: &[u8; 8] = b"MOONWAV1";

/// Bytes per kept coefficient: u32 index and f64 value.
const ENTRY: usize = 12;

/// Radius model `r = base(φ, λ) + detail(φ, λ)`, in metres.
#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    /// Spherical-harmonic expansion of the global shape (radius, not height).
    pub base: Coeffs,
    /// The wavelet the coefficients belong to.
    pub wavelet: Wavelet,
    /// Number of decomposition levels.
    pub levels: usize,
    /// Kept coefficients as (index into the transformed grid, value), in metres.
    pub kept: Vec<(u32, f64)>,
    /// The inverse transform of the kept coefficients on the source grid, in metres.
    detail: Grid,
}

impl Model {
    /// Builds a model from `sparse`, a transformed grid with every dropped coefficient zero.
    ///
    /// # Panics
    ///
    /// Panics if the grid cannot take `levels` levels (see [`Wavelet::inverse`]) or has
    /// more than `u32::MAX` samples.
    #[must_use]
    pub fn new(base: Coeffs, wavelet: Wavelet, levels: usize, sparse: Grid) -> Self {
        let kept = sparse
            .data
            .iter()
            .enumerate()
            .filter(|(_, c)| **c != 0.0)
            .map(|(i, &c)| (u32::try_from(i).expect("grid index fits u32"), c))
            .collect();
        let mut detail = sparse;
        wavelet.inverse(&mut detail, levels);

        Self {
            base,
            wavelet,
            levels,
            kept,
            detail,
        }
    }

    /// Numbers the model costs: base coefficients plus one per kept coefficient (positions
    /// not counted).
    #[must_use]
    pub fn params(&self) -> usize {
        (self.base.lmax + 1).pow(2) + self.kept.len()
    }

    /// Radius on a pixel-registered `rows × cols` grid, metres; the detail is interpolated
    /// bilinearly from the source grid.
    #[must_use]
    pub fn grid(&self, rows: usize, cols: usize) -> Grid {
        let mut out = synthesis::grid(&self.base, rows, cols);
        for j in 0..rows {
            let colatitude = out.colatitude(j);
            for k in 0..cols {
                out.data[j * cols + k] += self.detail.sample(colatitude, out.longitude(k));
            }
        }

        out
    }

    /// Height in metres above the reference sphere at `lat`/east `lon` in degrees.
    ///
    /// Costs O(base L²); fine for a readout, not for grids.
    #[must_use]
    pub fn height(&self, lat: f64, lon: f64) -> f64 {
        let detail = self
            .detail
            .sample((90.0 - lat).to_radians(), lon.to_radians());

        Evaluator::new(self.base.clone()).height(lat, lon) + detail
    }

    /// Writes the model to `path`.
    ///
    /// # Errors
    ///
    /// Returns any I/O error from creating or writing `path`.
    pub fn save(&self, path: &Path) -> io::Result<()> {
        let mut w = BufWriter::new(File::create(path)?);
        let u32_of = |n: usize| u32::try_from(n).map_err(io::Error::other);
        w.write_all(MAGIC)?;
        w.write_all(&[
            match self.wavelet {
                Wavelet::Haar => 0,
                Wavelet::Cdf97 => 1,
            },
            u8::try_from(self.levels).map_err(io::Error::other)?,
        ])?;
        for n in [self.detail.rows, self.detail.cols, self.kept.len()] {
            w.write_all(&u32_of(n)?.to_le_bytes())?;
        }
        for (i, c) in &self.kept {
            w.write_all(&i.to_le_bytes())?;
            w.write_all(&c.to_le_bytes())?;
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
    /// Returns `InvalidData` if the magic or wavelet is unknown, the grid cannot take the
    /// stored levels, an index lies outside the grid, the file is shorter than its header
    /// says, or the base coefficients fail to parse.
    pub fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        let invalid = |what: &str| io::Error::new(io::ErrorKind::InvalidData, what.to_owned());
        let rest = bytes
            .strip_prefix(MAGIC)
            .ok_or_else(|| invalid("not a wavelet model"))?;
        let ([family, levels], rest) = rest
            .split_first_chunk::<2>()
            .map(|(h, r)| (*h, r))
            .ok_or_else(|| invalid("truncated header"))?;
        let wavelet = match family {
            0 => Wavelet::Haar,
            1 => Wavelet::Cdf97,
            _ => return Err(invalid("unknown wavelet")),
        };
        let mut header = [0usize; 3];
        let mut rest = rest;
        for n in &mut header {
            let (b, r) = rest
                .split_first_chunk::<4>()
                .ok_or_else(|| invalid("truncated header"))?;
            *n = usize::try_from(u32::from_le_bytes(*b)).map_err(io::Error::other)?;
            rest = r;
        }
        let [rows, cols, count] = header;
        let levels = usize::from(levels);
        let block = 1usize
            .checked_shl(u32::try_from(levels).map_err(io::Error::other)?)
            .ok_or_else(|| invalid("too many levels"))?;
        if !rows.is_multiple_of(block)
            || !cols.is_multiple_of(block)
            || rows / block < 2
            || cols / block < 2
        {
            return Err(invalid("grid cannot take the stored levels"));
        }

        let (body, base) = count
            .checked_mul(ENTRY)
            .and_then(|n| rest.split_at_checked(n))
            .ok_or_else(|| invalid("truncated coefficients"))?;
        let mut sparse = Grid::zeros(rows, cols);
        for entry in body.as_chunks::<ENTRY>().0 {
            let (i, c) = entry.split_first_chunk::<4>().unwrap_or((&[0; 4], &[]));
            let c = c.first_chunk::<8>().ok_or_else(|| invalid("short entry"))?;
            let i = usize::try_from(u32::from_le_bytes(*i)).map_err(io::Error::other)?;
            let c = f64::from_le_bytes(*c);
            *sparse
                .data
                .get_mut(i)
                .ok_or_else(|| invalid("index outside the grid"))? = c;
        }

        Ok(Self::new(
            Coeffs::from_bytes(base)?,
            wavelet,
            levels,
            sparse,
        ))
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
        let mut sparse = Grid::zeros(16, 32);
        sparse.data[3] = 120.0;
        sparse.data[200] = -45.5;
        let model = Model::new(base, Wavelet::Cdf97, 2, sparse);

        let path = std::env::temp_dir().join(format!("moonfft-wavelet-{}.bin", std::process::id()));
        model.save(&path).expect("model saves");
        let loaded = Model::load(&path).expect("model loads");
        std::fs::remove_file(&path).expect("temporary file removes");

        assert_eq!(loaded, model);
        assert_eq!(model.kept, vec![(3, 120.0), (200, -45.5)]);
        assert_eq!(model.params(), 16 + 2);
    }

    #[test]
    fn grid_sample_interpolates_between_pixels() {
        let mut grid = Grid::zeros(2, 4);
        grid.data = vec![0.0, 4.0, 8.0, 4.0, 0.0, 4.0, 8.0, 4.0];
        // Between columns 0 and 1 (longitudes 45° and 135°), in the middle: 2.
        let v = grid.sample(std::f64::consts::FRAC_PI_4, std::f64::consts::FRAC_PI_2);
        assert!((v - 2.0).abs() < 1e-12, "{v}");
        // Wraps from the last column (315°) to the first (45°) across 0°.
        let v = grid.sample(std::f64::consts::FRAC_PI_4, 0.0);
        assert!((v - 2.0).abs() < 1e-12, "{v}");
        // Just west of column 0's centre, `rem_euclid` rounds the position up to exactly
        // `cols`; that must wrap to column 0 and stay inside the row.
        let x = std::f64::consts::FRAC_PI_4.next_down();
        assert_eq!(
            ((x / std::f64::consts::TAU) * 4.0 - 0.5).rem_euclid(4.0),
            4.0
        );
        let v = grid.sample(std::f64::consts::FRAC_PI_4, x);
        assert!(v.abs() < 1e-12, "{v}");
    }
}
