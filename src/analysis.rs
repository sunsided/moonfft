//! Forward spherical-harmonic transform: pixel-registered grid to coefficients.
//!
//! The grid rows sit at `θ_j = (j + ½)π/N`, the nodes of Fejér's first rule, so the latitude
//! integral is a weighted row sum with no resampling. Per row:
//!
//! 1. real FFT over the `M` longitudes, shifted by half a pixel: `F_m = X_m · e^{−imΔ/2}`;
//! 2. `C_lm += k · w_j · P̄_lm(cos θ_j) · Re F_m`, `S_lm += k · w_j · P̄_lm(cos θ_j) · (−Im F_m)`,
//!    with `k = Δ / 4π` and `Δ = 2π/M`.
//!
//! The result is exact for fields band-limited to `L` when `2L < N` and `2L < M`. Real
//! topography is not band-limited: power above degree `N − L` aliases into the result.

use std::f64::consts::{PI, TAU};
use std::thread;

use realfft::RealFftPlanner;
use realfft::num_complex::Complex64;

use crate::coeffs::Coeffs;
use crate::grid::Grid;
use crate::legendre::{Legendre, column_start, table_len};
use crate::real;

/// Fejér first-rule weights for `n` nodes at `θ_j = (j + ½)π/n`, for `∫₀^π f(θ) sin θ dθ`.
///
/// Exact for polynomials in `cos θ` of degree below `n`. The weights sum to 2.
#[must_use]
pub fn fejer_weights(n: usize) -> Vec<f64> {
    (0..n)
        .map(|j| {
            let theta = (real(j) + 0.5) * PI / real(n);
            let series: f64 = (1..=n / 2)
                .map(|k| {
                    let k = real(k);
                    (2.0 * k * theta).cos() / (4.0 * k * k - 1.0)
                })
                .sum();
            2.0 / real(n) * (1.0 - 2.0 * series)
        })
        .collect()
}

/// Expands `grid` into spherical harmonics up to degree `lmax`, using all available cores.
///
/// # Panics
///
/// Panics unless `2·lmax < grid.rows` and `2·lmax < grid.cols` (needed for exact quadrature).
#[must_use]
pub fn analyze(grid: &Grid, lmax: usize) -> Coeffs {
    assert!(
        2 * lmax < grid.rows,
        "lmax {lmax} needs more than {} rows",
        2 * lmax
    );
    assert!(
        2 * lmax < grid.cols,
        "lmax {lmax} needs more than {} columns",
        2 * lmax
    );

    let weights = fejer_weights(grid.rows);
    let legendre = Legendre::new(lmax);
    let threads = crate::threads();
    if threads == 1 {
        return analyze_rows(grid, 0..grid.rows, &weights, &legendre);
    }

    let chunk = grid.rows.div_ceil(threads);

    let partials: Vec<Coeffs> = thread::scope(|scope| {
        let handles: Vec<_> = (0..grid.rows)
            .step_by(chunk)
            .map(|first| {
                let rows = first..(first + chunk).min(grid.rows);
                let (weights, legendre) = (&weights, &legendre);
                scope.spawn(move || analyze_rows(grid, rows, weights, legendre))
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("analysis thread panicked"))
            .collect()
    });

    sum(partials, lmax)
}

/// Accumulates the contribution of `rows` of `grid` into a fresh coefficient set.
fn analyze_rows(
    grid: &Grid,
    rows: std::ops::Range<usize>,
    weights: &[f64],
    legendre: &Legendre,
) -> Coeffs {
    let lmax = legendre.lmax();
    let fft = RealFftPlanner::<f64>::new().plan_fft_forward(grid.cols);
    let mut input = fft.make_input_vec();
    let mut spectrum = fft.make_output_vec();
    let mut p = vec![0.0; table_len(lmax)];
    let mut out = Coeffs::zeros(lmax);
    let delta = TAU / real(grid.cols);

    for j in rows {
        input.copy_from_slice(grid.row(j));
        fft.process(&mut input, &mut spectrum)
            .expect("buffer sizes come from the plan");
        let theta = grid.colatitude(j);
        legendre.fill(theta.cos(), theta.sin(), &mut p);
        let k = delta / (4.0 * PI) * weights[j];
        for (m, x) in spectrum.iter().enumerate().take(lmax + 1) {
            let f = x * Complex64::from_polar(k, -(real(m)) * delta / 2.0);
            accumulate_column(&mut out, &p, m, f.re, -f.im);
        }
    }

    out
}

/// Adds `P̄_lm · cos_part` to `C_lm` and `P̄_lm · sin_part` to `S_lm` for every `l` in column `m`.
fn accumulate_column(out: &mut Coeffs, p: &[f64], m: usize, cos_part: f64, sin_part: f64) {
    let start = column_start(out.lmax, m);
    let end = start + out.lmax - m + 1;
    for ((c, s), pl) in out.c[start..end]
        .iter_mut()
        .zip(&mut out.s[start..end])
        .zip(&p[start..end])
    {
        *c += pl * cos_part;
        *s += pl * sin_part;
    }
}

/// Sums per-thread partial coefficient sets.
fn sum(partials: Vec<Coeffs>, lmax: usize) -> Coeffs {
    partials
        .into_iter()
        .fold(Coeffs::zeros(lmax), |mut acc, part| {
            acc.c.iter_mut().zip(&part.c).for_each(|(a, b)| *a += b);
            acc.s.iter_mut().zip(&part.s).for_each(|(a, b)| *a += b);
            acc
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synthesis;

    #[test]
    fn fejer_integrates_polynomials_exactly() {
        let n = 33;
        let w = fejer_weights(n);
        for power in 0..33 {
            let got: f64 = w
                .iter()
                .enumerate()
                .map(|(j, wj)| wj * ((real(j) + 0.5) * PI / real(n)).cos().powi(power))
                .sum();
            let want = if power % 2 == 0 {
                2.0 / f64::from(power + 1)
            } else {
                0.0
            };
            assert!((got - want).abs() < 1e-13, "cos^{power}: {got} vs {want}");
        }
    }

    #[test]
    fn synthesis_then_analysis_round_trips() {
        let lmax = 64;
        let mut want = Coeffs::zeros(lmax);
        let mut seed = 12345_u64;
        for m in 0..=lmax {
            for l in m..=lmax {
                let c = next_uniform(&mut seed);
                let s = if m == 0 { 0.0 } else { next_uniform(&mut seed) };
                want.set(l, m, c, s);
            }
        }

        let grid = synthesis::grid(&want, 130, 260);
        let got = analyze(&grid, lmax);
        let err = got
            .c
            .iter()
            .chain(&got.s)
            .zip(want.c.iter().chain(&want.s))
            .map(|(a, b)| (a - b).abs());
        assert!(err.fold(0.0, f64::max) < 1e-12);
    }

    /// Deterministic pseudo-random number in [−1, 1) (64-bit LCG, top 32 bits).
    fn next_uniform(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let top = u32::try_from(*state >> 32).expect("32 bits remain");
        f64::from(top) / f64::from(1u32 << 31) - 1.0
    }
}
