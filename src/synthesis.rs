//! Inverse spherical-harmonic transform: coefficients to heights.
//!
//! - [`Evaluator::height`] evaluates the 2D function at one point, `O(L²)`.
//! - [`grid`] fills a whole pixel-registered grid: per row, Legendre sums give the Fourier
//!   coefficients `A_m = Σ_l C_lm P̄_lm`, `B_m = Σ_l S_lm P̄_lm`, and one inverse real FFT gives
//!   the row. `O(L²)` per row plus the FFT.

use std::f64::consts::TAU;
use std::thread;

use realfft::RealFftPlanner;
use realfft::num_complex::Complex64;

use crate::REFERENCE_RADIUS;
use crate::coeffs::Coeffs;
use crate::grid::Grid;
use crate::legendre::{Legendre, column_start, table_len};
use crate::real;

/// Evaluates the expansion at single points, reusing its Legendre tables between calls.
#[derive(Debug, Clone)]
pub struct Evaluator {
    /// The expansion being evaluated.
    coeffs: Coeffs,
    /// Recursion constants for `coeffs.lmax`.
    legendre: Legendre,
    /// Scratch table of `P̄_lm` at the current latitude.
    p: Vec<f64>,
}

impl Evaluator {
    /// Prepares an evaluator; costs about one Legendre table worth of square roots.
    #[must_use]
    pub fn new(coeffs: Coeffs) -> Self {
        let legendre = Legendre::new(coeffs.lmax);
        let p = vec![0.0; table_len(coeffs.lmax)];

        Self {
            coeffs,
            legendre,
            p,
        }
    }

    /// The expansion being evaluated.
    #[must_use]
    pub fn coeffs(&self) -> &Coeffs {
        &self.coeffs
    }

    /// Planetary radius in metres at latitude `lat` and east longitude `lon`, both in degrees.
    pub fn radius(&mut self, lat: f64, lon: f64) -> f64 {
        let (phi, lambda) = (lat.to_radians(), lon.to_radians());
        self.legendre.fill(phi.sin(), phi.cos().abs(), &mut self.p);

        (0..=self.coeffs.lmax)
            .map(|m| {
                let (a, b) = fourier_coefficient(&self.coeffs, &self.p, m);
                let (sin, cos) = (real(m) * lambda).sin_cos();
                a * cos + b * sin
            })
            .sum()
    }

    /// Height in metres above the [`REFERENCE_RADIUS`] sphere at `lat`/`lon` in degrees.
    pub fn height(&mut self, lat: f64, lon: f64) -> f64 {
        self.radius(lat, lon) - REFERENCE_RADIUS
    }
}

/// Returns `(A_m, B_m) = (Σ_l C_lm P̄_lm, Σ_l S_lm P̄_lm)` for one order `m`.
fn fourier_coefficient(coeffs: &Coeffs, p: &[f64], m: usize) -> (f64, f64) {
    let start = column_start(coeffs.lmax, m);
    let end = start + coeffs.lmax - m + 1;
    let p = &p[start..end];
    let a = coeffs.c[start..end].iter().zip(p).map(|(c, p)| c * p).sum();
    let b = coeffs.s[start..end].iter().zip(p).map(|(s, p)| s * p).sum();

    (a, b)
}

/// Synthesises the radius on a pixel-registered `rows × cols` grid, using all cores.
///
/// # Panics
///
/// Panics unless `2·lmax < cols` (the row FFT must resolve every order).
#[must_use]
pub fn grid(coeffs: &Coeffs, rows: usize, cols: usize) -> Grid {
    assert!(
        2 * coeffs.lmax < cols,
        "lmax {} needs more than {} columns",
        coeffs.lmax,
        2 * coeffs.lmax
    );

    let mut out = Grid::zeros(rows, cols);
    let legendre = Legendre::new(coeffs.lmax);
    let threads = crate::threads();
    if threads == 1 {
        synthesize_rows(coeffs, &legendre, (rows, cols), 0, &mut out.data);
        return out;
    }

    let chunk_rows = rows.div_ceil(threads).max(1);

    thread::scope(|scope| {
        for (i, chunk) in out.data.chunks_mut(chunk_rows * cols).enumerate() {
            let legendre = &legendre;
            scope.spawn(move || {
                synthesize_rows(coeffs, legendre, (rows, cols), i * chunk_rows, chunk);
            });
        }
    });

    out
}

/// Fills `chunk` (whole rows starting at row `first` of a `(rows, cols)` grid) with radii.
fn synthesize_rows(
    coeffs: &Coeffs,
    legendre: &Legendre,
    (rows, cols): (usize, usize),
    first: usize,
    chunk: &mut [f64],
) {
    let fft = RealFftPlanner::<f64>::new().plan_fft_inverse(cols);
    let mut spectrum = fft.make_input_vec();
    let mut p = vec![0.0; table_len(coeffs.lmax)];
    let delta = TAU / real(cols);

    for (j, row) in chunk.chunks_mut(cols).enumerate() {
        let theta = (real(first + j) + 0.5) * std::f64::consts::PI / real(rows);
        legendre.fill(theta.cos(), theta.sin(), &mut p);
        spectrum.fill(Complex64::ZERO);
        for (m, x) in spectrum.iter_mut().enumerate().take(coeffs.lmax + 1) {
            let (a, b) = fourier_coefficient(coeffs, &p, m);
            let half = if m == 0 { 1.0 } else { 0.5 };
            *x = Complex64::new(a, -b) * Complex64::from_polar(half, real(m) * delta / 2.0);
        }

        spectrum[0].im = 0.0;
        fft.process(&mut spectrum, row)
            .expect("buffer sizes come from the plan");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn point_evaluation_matches_grid_nodes() {
        let lmax = 40;
        let mut coeffs = Coeffs::zeros(lmax);
        for m in 0..=lmax {
            for l in m..=lmax {
                let s = if m == 0 {
                    0.0
                } else {
                    real(l * 3 + m) % 7.0 - 3.0
                };
                coeffs.set(l, m, real((l * 5 + m * 11) % 13) - 6.0, s);
            }
        }

        let grid = grid(&coeffs, 50, 100);
        let mut eval = Evaluator::new(coeffs);
        for (j, k) in [(0, 0), (7, 33), (25, 50), (49, 99)] {
            let lat = 90.0 - grid.colatitude(j).to_degrees();
            let lon = grid.longitude(k).to_degrees();
            let diff = eval.radius(lat, lon) - grid.row(j)[k];
            assert!(diff.abs() < 1e-9, "({j}, {k}): {diff}");
        }
    }
}
