//! Discrete wavelet transforms on the pixel-registered grid: a sparse alternative basis.
//!
//! A 2D Mallat decomposition straight on the equirectangular [`Grid`]: each level transforms
//! the rows (periodic in longitude), then the columns (mirrored at the poles) of the current
//! low-pass block. The grid is not resampled, so the poles are oversampled; [`Ranking`]
//! accounts for this by weighting every coefficient with the area of the pixels it covers,
//! so a k-term approximation keeps what matters for the area-weighted error.
//!
//! [`Wavelet::Haar`] is orthonormal. [`Wavelet::Cdf97`] is the biorthogonal CDF 9/7 of
//! JPEG 2000 in lifting form, close to orthonormal. [`Ranking`] measures the norm of each
//! band's synthesis functions instead of assuming it. [`model::Model`] stores a k-term
//! approximation for the viewer.

pub mod model;

use crate::grid::Grid;
use crate::splat::Lattice;

/// CDF 9/7 lifting steps (Daubechies & Sweldens 1998): predict, update, predict, update.
const CDF97: [f64; 4] = [
    -1.586_134_342_059_924,
    -0.052_980_118_572_961,
    0.882_911_075_530_934,
    0.443_506_852_043_971,
];

/// CDF 9/7 scaling between the low-pass and high-pass halves.
const CDF97_K: f64 = 1.230_174_104_914_001;

/// The wavelet family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wavelet {
    /// Orthonormal Haar: box averages and differences, 2 taps.
    Haar,
    /// Biorthogonal Cohen–Daubechies–Feauveau 9/7, smooth (9 and 7 taps).
    Cdf97,
}

/// How a line continues past its ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ends {
    /// Wraps around, as longitude does.
    Periodic,
    /// Mirrors about the end samples (whole-sample symmetric), used at the poles.
    Mirror,
}

impl Wavelet {
    /// Transforms `grid` in place over `levels` levels.
    ///
    /// # Panics
    ///
    /// Panics unless `rows` and `cols` are divisible by `2^levels` with at least 2 samples
    /// left in each direction.
    pub fn forward(self, grid: &mut Grid, levels: usize) {
        check(grid, levels);
        for level in 0..levels {
            let (rows, cols) = (grid.rows >> level, grid.cols >> level);
            self.rows(grid, rows, cols, false);
            self.columns(grid, rows, cols, false);
        }
    }

    /// Inverts [`Wavelet::forward`] in place.
    ///
    /// # Panics
    ///
    /// Panics under the same conditions as [`Wavelet::forward`].
    pub fn inverse(self, grid: &mut Grid, levels: usize) {
        check(grid, levels);
        for level in (0..levels).rev() {
            let (rows, cols) = (grid.rows >> level, grid.cols >> level);
            self.columns(grid, rows, cols, true);
            self.rows(grid, rows, cols, true);
        }
    }

    /// Transforms the first `cols` samples of the first `rows` rows.
    fn rows(self, grid: &mut Grid, rows: usize, cols: usize, inverse: bool) {
        let stride = grid.cols;
        for j in 0..rows {
            let line = &mut grid.data[j * stride..j * stride + cols];
            self.line(line, Ends::Periodic, inverse);
        }
    }

    /// Transforms the first `rows` samples of the first `cols` columns.
    fn columns(self, grid: &mut Grid, rows: usize, cols: usize, inverse: bool) {
        let stride = grid.cols;
        let mut line = vec![0.0; rows];
        for k in 0..cols {
            for (j, v) in line.iter_mut().enumerate() {
                *v = grid.data[j * stride + k];
            }
            self.line(&mut line, Ends::Mirror, inverse);
            for (j, v) in line.iter().enumerate() {
                grid.data[j * stride + k] = *v;
            }
        }
    }

    /// One level of the 1D transform: `line` (even length) becomes low-pass half, then
    /// high-pass half; or back with `inverse`.
    fn line(self, line: &mut [f64], ends: Ends, inverse: bool) {
        let half = line.len() / 2;
        let mut low = vec![0.0; half];
        let mut high = vec![0.0; half];
        if inverse {
            low.copy_from_slice(&line[..half]);
            high.copy_from_slice(&line[half..]);
            self.merge(&mut low, &mut high, ends);
            for i in 0..half {
                line[2 * i] = low[i];
                line[2 * i + 1] = high[i];
            }
        } else {
            for i in 0..half {
                low[i] = line[2 * i];
                high[i] = line[2 * i + 1];
            }
            self.split(&mut low, &mut high, ends);
            line[..half].copy_from_slice(&low);
            line[half..].copy_from_slice(&high);
        }
    }

    /// Lifts even samples `low` and odd samples `high` into low-pass and high-pass bands.
    fn split(self, low: &mut [f64], high: &mut [f64], ends: Ends) {
        match self {
            Self::Haar => {
                for (s, d) in low.iter_mut().zip(high.iter_mut()) {
                    (*s, *d) = (
                        (*s + *d) * std::f64::consts::FRAC_1_SQRT_2,
                        (*d - *s) * std::f64::consts::FRAC_1_SQRT_2,
                    );
                }
            }
            Self::Cdf97 => {
                for (step, &c) in CDF97.iter().enumerate() {
                    if step % 2 == 0 {
                        predict(low, high, c, ends);
                    } else {
                        update(low, high, c, ends);
                    }
                }
                for s in low.iter_mut() {
                    *s /= CDF97_K;
                }
                for d in high.iter_mut() {
                    *d *= CDF97_K;
                }
            }
        }
    }

    /// Inverts [`Wavelet::split`].
    fn merge(self, low: &mut [f64], high: &mut [f64], ends: Ends) {
        match self {
            Self::Haar => {
                for (s, d) in low.iter_mut().zip(high.iter_mut()) {
                    (*s, *d) = (
                        (*s - *d) * std::f64::consts::FRAC_1_SQRT_2,
                        (*s + *d) * std::f64::consts::FRAC_1_SQRT_2,
                    );
                }
            }
            Self::Cdf97 => {
                for s in low.iter_mut() {
                    *s *= CDF97_K;
                }
                for d in high.iter_mut() {
                    *d /= CDF97_K;
                }
                for (step, &c) in CDF97.iter().enumerate().rev() {
                    if step % 2 == 0 {
                        predict(low, high, -c, ends);
                    } else {
                        update(low, high, -c, ends);
                    }
                }
            }
        }
    }
}

/// Lifting predict step: each odd sample gains `c` times its two even neighbours.
fn predict(low: &[f64], high: &mut [f64], c: f64, ends: Ends) {
    let n = low.len();
    for (i, d) in high.iter_mut().enumerate() {
        let right = match (i + 1 < n, ends) {
            (true, _) => low[i + 1],
            (false, Ends::Periodic) => low[0],
            // Sample 2n mirrors onto 2n − 2.
            (false, Ends::Mirror) => low[n - 1],
        };
        *d += c * (low[i] + right);
    }
}

/// Lifting update step: each even sample gains `c` times its two odd neighbours.
fn update(low: &mut [f64], high: &[f64], c: f64, ends: Ends) {
    let n = high.len();
    for (i, s) in low.iter_mut().enumerate() {
        let left = match (i > 0, ends) {
            (true, _) => high[i - 1],
            (false, Ends::Periodic) => high[n - 1],
            // Sample −1 mirrors onto 1.
            (false, Ends::Mirror) => high[0],
        };
        *s += c * (left + high[i]);
    }
}

/// Panics unless `levels` halvings of `grid` leave whole blocks of at least 2 × 2.
fn check(grid: &Grid, levels: usize) {
    let block = 1 << levels;
    assert!(
        grid.rows.is_multiple_of(block)
            && grid.cols.is_multiple_of(block)
            && grid.rows / block >= 2
            && grid.cols / block >= 2,
        "a {}×{} grid cannot take {levels} wavelet levels",
        grid.rows,
        grid.cols
    );
}

/// Orders the coefficients of a transformed grid by how much each one contributes to the
/// area-weighted squared norm of the field.
#[derive(Debug, Clone)]
pub struct Ranking {
    /// Coefficient indices into `Grid::data`, most important first.
    pub order: Vec<usize>,
}

impl Ranking {
    /// Ranks the coefficients of `coeffs`, the output of `wavelet.forward(_, levels)`.
    ///
    /// The score of a coefficient is `c² · ‖ψ‖² · w`, with `‖ψ‖²` the squared norm of its
    /// band's synthesis function (measured by inverting a unit impulse) and `w` the area
    /// weight of the grid row at the centre of its support.
    #[must_use]
    pub fn new(coeffs: &Grid, wavelet: Wavelet, levels: usize) -> Self {
        let lattice = Lattice::new(coeffs.rows, coeffs.cols);
        let norms = band_norms(coeffs.rows, coeffs.cols, wavelet, levels);
        let score: Vec<f64> = coeffs
            .data
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let (j, k) = (i / coeffs.cols, i % coeffs.cols);
                let (band, row) = locate(coeffs.rows, coeffs.cols, levels, j, k);
                c * c * norms[band] * lattice.weight(row)
            })
            .collect();
        let mut order: Vec<usize> = (0..score.len()).collect();
        order.sort_unstable_by(|&a, &b| score[b].total_cmp(&score[a]));

        Self { order }
    }

    /// Keeps the `k` highest-ranked coefficients of `coeffs` and zeroes the rest.
    #[must_use]
    pub fn keep(&self, coeffs: &Grid, k: usize) -> Grid {
        let mut out = Grid::zeros(coeffs.rows, coeffs.cols);
        for &i in self.order.iter().take(k) {
            out.data[i] = coeffs.data[i];
        }

        out
    }
}

/// Band of coefficient `(j, k)` and the grid row at the centre of its support.
///
/// Bands are numbered `3·(level − 1) + {0, 1, 2}` for the detail bands (high in longitude,
/// high in latitude, both) of levels 1..=`levels`, and `3·levels` for the final low-pass.
fn locate(rows: usize, cols: usize, levels: usize, j: usize, k: usize) -> (usize, usize) {
    for level in 1..=levels {
        let (r, c) = (rows >> level, cols >> level);
        let (high_j, high_k) = (j >= r, k >= c);
        if j < 2 * r && k < 2 * c && (high_j || high_k) {
            let band = 3 * (level - 1) + usize::from(high_j) * 2 + usize::from(high_k) - 1;
            let row = ((j % r) << level) + (1 << (level - 1));
            return (band, row.min(rows - 1));
        }
    }

    let row = (j << levels) + (1 << levels) / 2;
    (3 * levels, row.min(rows - 1))
}

/// Squared norm of one synthesis function per band, numbered as in [`locate`], measured
/// at the equator so that neither end of a line is involved.
fn band_norms(rows: usize, cols: usize, wavelet: Wavelet, levels: usize) -> Vec<f64> {
    let mut norms = vec![0.0; 3 * levels + 1];
    for (band, norm) in norms.iter_mut().enumerate() {
        let (level, offset) = if band == 3 * levels {
            (levels, (0, 0))
        } else {
            let level = band / 3 + 1;
            let kind = band % 3 + 1;
            (level, (kind / 2, kind % 2))
        };
        let (r, c) = (rows >> level, cols >> level);
        let mut grid = Grid::zeros(rows, cols);
        grid.data[(offset.0 * r + r / 2) * cols + offset.1 * c + c / 2] = 1.0;
        wavelet.inverse(&mut grid, levels);
        *norm = grid.data.iter().map(|v| v * v).sum();
    }

    norms
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A smooth field with some sharp features, 32 × 64.
    fn field() -> Grid {
        let (rows, cols) = (32, 64);
        let mut grid = Grid::zeros(rows, cols);
        for j in 0..rows {
            for k in 0..cols {
                let (t, l) = (grid.colatitude(j), grid.longitude(k));
                grid.data[j * cols + k] =
                    (3.0 * t).sin() * (2.0 * l).cos() + f64::from(u8::from((j + k) % 7 == 0));
            }
        }

        grid
    }

    #[test]
    fn round_trip_is_exact() {
        for wavelet in [Wavelet::Haar, Wavelet::Cdf97] {
            let original = field();
            let mut grid = original.clone();
            wavelet.forward(&mut grid, 3);
            assert_ne!(grid, original);
            wavelet.inverse(&mut grid, 3);
            let err = grid
                .data
                .iter()
                .zip(&original.data)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(err < 1e-10, "{wavelet:?}: {err}");
        }
    }

    #[test]
    fn haar_preserves_energy() {
        let original = field();
        let mut grid = original.clone();
        Wavelet::Haar.forward(&mut grid, 3);
        let energy = |g: &Grid| g.data.iter().map(|v| v * v).sum::<f64>();
        assert!((energy(&grid) - energy(&original)).abs() < 1e-9 * energy(&original));
        assert!(
            band_norms(32, 64, Wavelet::Haar, 3)
                .iter()
                .all(|n| (n - 1.0).abs() < 1e-12)
        );
    }

    #[test]
    fn more_terms_never_hurt_and_all_terms_are_exact() {
        let original = field();
        let lattice = Lattice::new(original.rows, original.cols);
        for wavelet in [Wavelet::Haar, Wavelet::Cdf97] {
            let mut coeffs = original.clone();
            wavelet.forward(&mut coeffs, 3);
            let ranking = Ranking::new(&coeffs, wavelet, 3);
            let rms = |k| {
                let mut approx = ranking.keep(&coeffs, k);
                wavelet.inverse(&mut approx, 3);
                for (a, o) in approx.data.iter_mut().zip(&original.data) {
                    *a -= o;
                }
                lattice.rms(&approx)
            };
            let errors: Vec<f64> = [50, 200, 800, 2048].into_iter().map(rms).collect();
            assert!(
                errors.windows(2).all(|w| w[1] <= w[0]),
                "{wavelet:?}: {errors:?}"
            );
            assert!(errors[3] < 1e-10, "{wavelet:?}: {errors:?}");
        }
    }
}
