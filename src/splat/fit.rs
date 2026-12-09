//! Fitting splats to a grid: greedy coarse-to-fine placement, then joint Adam refinement.
//!
//! ```mermaid
//! flowchart LR
//!     T[target grid] --> R[residual]
//!     R --> B[blur at σ_k]
//!     B --> N[local extrema]
//!     N --> P[exact projection: amplitude, gain]
//!     P -->|gain > threshold| S[accepted splats]
//!     S -->|subtract, next finer σ| R
//!     S --> A[Adam: all parameters jointly]
//! ```
//!
//! Both stages minimise the same area-weighted mean squared error that [`Lattice::rms`]
//! reports, so polar pixels, which the grid oversamples, do not dominate the fit.

use std::ops::RangeInclusive;
use std::thread;

use super::{Lattice, Splat, frame, gradient, render};
use crate::grid::Grid;
use crate::real;

/// Ratio between successive greedy scales.
const SCALE_STEP: f64 = std::f64::consts::SQRT_2;

/// Adam's first- and second-moment decay rates and its denominator guard.
const ADAM: (f64, f64, f64) = (0.9, 0.999, 1e-8);

/// Places splats coarse to fine on the residual of `target`.
///
/// At each width from `sigma.end()` down to `sigma.start()` (steps of √2), the residual is
/// blurred at that width, its local extrema become candidates, and each candidate gets the
/// least-squares amplitude (and halo amplitude when `halo` is set). A candidate is kept when
/// it lowers the mean squared error by more than `threshold` m²; kept splats are subtracted
/// before the next, finer width.
///
/// # Panics
///
/// Panics unless `0 < sigma.start() <= sigma.end() < ∞`.
#[must_use]
pub fn greedy(
    target: &Grid,
    lattice: &Lattice,
    sigma: &RangeInclusive<f64>,
    threshold: f64,
    halo: bool,
) -> Vec<Splat> {
    assert!(
        *sigma.start() > 0.0 && sigma.start() <= sigma.end() && sigma.end().is_finite(),
        "splat widths must satisfy 0 < min <= max < ∞, got {sigma:?}"
    );

    let mut residual = target.clone();
    let mut splats = Vec::new();
    let mut width = *sigma.end();
    while width >= *sigma.start() * 0.999 {
        let blurred = blur(&residual, lattice, width);
        let candidates = extrema(&blurred, lattice, width);
        let shape = Shape { sigma: width, halo };
        let batch = project(&candidates, &residual, lattice, shape, threshold);
        let model = render(&batch, lattice);
        for (r, m) in residual.data.iter_mut().zip(&model.data) {
            *r -= m;
        }

        splats.extend(batch);
        width /= SCALE_STEP;
    }

    splats
}

/// Refines all splat parameters jointly with Adam for `iterations` steps.
///
/// Steps are scaled per parameter kind so one learning `rate` suits all: centres move in
/// units of their own `σ`, widths in `ln σ` (clamped to `sigma`), amplitudes in units of
/// the target's RMS. Halo amplitudes stay fixed unless `halo` is set. The rate decays along a
/// cosine to a tenth. Returns the area-weighted RMS misfit before each step and after the
/// last.
pub fn refine(
    splats: &mut [Splat],
    target: &Grid,
    lattice: &Lattice,
    sigma: &RangeInclusive<f64>,
    (iterations, rate): (usize, f64),
    halo: bool,
) -> Vec<f64> {
    let scale = lattice.rms(target).max(1e-9);
    let mut moments = vec![[[0.0; 2]; 5]; splats.len()];
    let mut history = Vec::with_capacity(iterations + 1);
    for step in 0..iterations {
        let (rms, sensitivity) = misfit(splats, target, lattice);
        history.push(rms);
        let grads = gradient(splats, lattice, &sensitivity);
        let progress = real(step) / real(iterations.max(1));
        let lr = rate * (0.55 + 0.45 * (std::f64::consts::PI * progress).cos());
        let t = i32::try_from(step + 1).unwrap_or(i32::MAX);
        for ((splat, grad), moment) in splats.iter_mut().zip(&grads).zip(&mut moments) {
            let (east, north) = frame(splat.centre);
            let g = [
                dot(grad.centre, east) * splat.sigma,
                dot(grad.centre, north) * splat.sigma,
                grad.log_sigma,
                grad.amplitude * scale,
                if halo { grad.halo * scale } else { 0.0 },
            ];
            let d = adam(moment, g, lr, t);
            apply(splat, d, (east, north), scale, sigma);
        }
    }

    history.push(misfit(splats, target, lattice).0);

    history
}

/// Area-weighted RMS of `model − target` and the per-pixel sensitivity `2 · w · error`.
fn misfit(splats: &[Splat], target: &Grid, lattice: &Lattice) -> (f64, Grid) {
    let mut out = render(splats, lattice);
    let mut sum = 0.0;
    for j in 0..lattice.rows {
        let w = lattice.weight(j);
        let row = j * lattice.cols..(j + 1) * lattice.cols;
        for (m, t) in out.data[row.clone()].iter_mut().zip(&target.data[row]) {
            let e = *m - t;
            sum += w * e * e;
            *m = 2.0 * w * e;
        }
    }

    (sum.sqrt(), out)
}

/// One Adam update of a splat's five scaled parameters: returns the step to subtract.
fn adam(moment: &mut [[f64; 2]; 5], g: [f64; 5], lr: f64, t: i32) -> [f64; 5] {
    let (b1, b2, eps) = ADAM;
    let mut d = [0.0; 5];
    for ((m, gi), di) in moment.iter_mut().zip(g).zip(&mut d) {
        m[0] = b1 * m[0] + (1.0 - b1) * gi;
        m[1] = b2 * m[1] + (1.0 - b2) * gi * gi;
        let mean = m[0] / (1.0 - b1.powi(t));
        let var = m[1] / (1.0 - b2.powi(t));
        *di = lr * mean / (var.sqrt() + eps);
    }

    d
}

/// Moves `splat` against the scaled step `d` = [east, north, ln σ, amplitude / scale,
/// halo / scale].
fn apply(
    splat: &mut Splat,
    d: [f64; 5],
    (east, north): ([f64; 3], [f64; 3]),
    scale: f64,
    sigma: &RangeInclusive<f64>,
) {
    let c = splat.centre;
    let moved: Vec<f64> = (0..3)
        .map(|i| c[i] - splat.sigma * (d[0] * east[i] + d[1] * north[i]))
        .collect();
    let norm = moved.iter().map(|v| v * v).sum::<f64>().sqrt();
    // A tangent step of chord length near 1 or more would no longer be a small move on the
    // sphere (and near √2 can pass through the origin); keep the centre instead.
    if norm.is_finite() && norm > 0.5 {
        splat.centre = [moved[0] / norm, moved[1] / norm, moved[2] / norm];
    }

    splat.sigma = (splat.sigma * (-d[2]).exp()).clamp(*sigma.start(), *sigma.end());
    splat.amplitude -= d[3] * scale;
    splat.halo -= d[4] * scale;
}

/// Approximate Gaussian blur of width `sigma` (radians): separable in longitude, then
/// colatitude, with the longitude width widened by `1/sin θ` and wrapping around.
///
/// Only used to find candidate centres, so the separable approximation is good enough.
fn blur(grid: &Grid, lattice: &Lattice, sigma: f64) -> Grid {
    let across = by_rows(lattice, |j, row| {
        blur_row(grid.row(j), lattice, j, sigma, row);
    });

    by_rows(lattice, |j, row| {
        blur_column(&across, lattice, j, sigma, row);
    })
}

/// Blurs row `j` of `src` along longitude into `out`.
fn blur_row(src: &[f64], lattice: &Lattice, j: usize, sigma: f64, out: &mut [f64]) {
    let cols = lattice.cols;
    let step = std::f64::consts::TAU / real(cols) * lattice.sin_colatitude(j);
    let width = sigma / step.max(1e-12);
    let radius = (3.0 * width).ceil();
    if radius >= real(cols / 2) {
        out.fill(src.iter().sum::<f64>() / real(cols));
        return;
    }

    let kernel = gaussian(width, radius);
    let r = kernel.len() / 2;
    for (k, o) in out.iter_mut().enumerate() {
        *o = kernel
            .iter()
            .enumerate()
            .map(|(i, w)| w * src[(k + cols + i - r) % cols])
            .sum();
    }
}

/// Blurs along colatitude into row `j` of the output, renormalising at the poles.
fn blur_column(src: &Grid, lattice: &Lattice, j: usize, sigma: f64, out: &mut [f64]) {
    let width = sigma / lattice.row_step();
    let kernel = gaussian(width, (3.0 * width).ceil());
    let r = kernel.len() / 2;
    let mut total = 0.0;
    out.fill(0.0);
    for (i, w) in kernel.iter().enumerate() {
        let Some(row) = (j + i).checked_sub(r).filter(|&row| row < lattice.rows) else {
            continue;
        };

        total += w;
        for (o, v) in out.iter_mut().zip(src.row(row)) {
            *o += w * v;
        }
    }

    for o in out {
        *o /= total;
    }
}

/// Normalised Gaussian kernel of standard deviation `width` pixels over `±radius` pixels.
fn gaussian(width: f64, radius: f64) -> Vec<f64> {
    let r = super::to_index(radius.max(1.0));
    let weights: Vec<f64> = (0..=2 * r)
        .map(|i| (-(real(i) - real(r)).powi(2) / (2.0 * width * width)).exp())
        .collect();
    let sum: f64 = weights.iter().sum();

    weights.into_iter().map(|w| w / sum).collect()
}

/// Pixels whose `|value|` is the largest within about `sigma` around them.
fn extrema(grid: &Grid, lattice: &Lattice, sigma: f64) -> Vec<(usize, usize)> {
    let reach = super::to_index((sigma / lattice.row_step()).round().max(1.0));
    let rows = lattice.rows;
    let cols = lattice.cols;
    let found = by_rows_collect(lattice, |j| {
        let sin = lattice.sin_colatitude(j).max(1e-9);
        let across = super::to_index((real(reach) / sin).ceil()).min(cols / 2);
        let mut hits = Vec::new();
        for k in 0..cols {
            let v = grid.data[j * cols + k].abs();
            let neighbours = (j.saturating_sub(reach)..=(j + reach).min(rows - 1))
                .flat_map(|jj| (0..=2 * across).map(move |i| (jj, (k + cols + i - across) % cols)));
            let peak = neighbours
                .filter(|&(jj, kk)| (jj, kk) != (j, k))
                .all(|(jj, kk)| grid.data[jj * cols + kk].abs() < v);
            if peak {
                hits.push((j, k));
            }
        }

        hits
    });

    found.into_iter().flatten().collect()
}

/// Width and kind of the splats one greedy pass places.
#[derive(Debug, Clone, Copy)]
struct Shape {
    /// Width `σ` in radians.
    sigma: f64,
    /// Whether splats get a halo.
    halo: bool,
}

/// Least-squares amplitudes for a splat of `shape` at each candidate; keeps those whose
/// mean-squared-error gain exceeds `threshold`.
fn project(
    candidates: &[(usize, usize)],
    residual: &Grid,
    lattice: &Lattice,
    shape: Shape,
    threshold: f64,
) -> Vec<Splat> {
    let grid = Grid {
        rows: lattice.rows,
        cols: lattice.cols,
        data: Vec::new(),
    };
    let chunk = candidates.len().div_ceil(crate::threads()).max(1);

    thread::scope(|scope| {
        let handles: Vec<_> = candidates
            .chunks(chunk)
            .map(|part| {
                let grid = &grid;
                scope.spawn(move || {
                    part.iter()
                        .filter_map(|&(j, k)| {
                            let at = (grid.colatitude(j), grid.longitude(k));
                            fit_at(at, residual, lattice, shape, threshold)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();

        handles
            .into_iter()
            .flat_map(|h| h.join().expect("projection thread panicked"))
            .collect()
    })
}

/// The least-squares splat of `shape` at `(colatitude, longitude)`, if its gain exceeds
/// `threshold`.
fn fit_at(
    (colatitude, longitude): (f64, f64),
    residual: &Grid,
    lattice: &Lattice,
    shape: Shape,
    threshold: f64,
) -> Option<Splat> {
    let mut splat = Splat::at(colatitude, longitude, shape.sigma, 1.0);
    splat.halo = if shape.halo { 1.0 } else { 0.0 };

    // Normal equations of the two components: Gram matrix and right-hand side.
    let (mut nn, mut nw, mut ww, mut rn, mut rw) = (0.0, 0.0, 0.0, 0.0, 0.0);
    lattice.visit(&splat, 0..lattice.rows, |j, k, d2| {
        let w = lattice.weight(j);
        let r = residual.data[j * lattice.cols + k];
        let (narrow, wide) = splat.kernel(d2);
        nn += w * narrow * narrow;
        nw += w * narrow * wide;
        ww += w * wide * wide;
        rn += w * r * narrow;
        rw += w * r * wide;
    });

    let det = nn * ww - nw * nw;
    if shape.halo && det > 1e-12 * nn * ww {
        splat.amplitude = (ww * rn - nw * rw) / det;
        splat.halo = (nn * rw - nw * rn) / det;
    } else {
        splat.amplitude = rn / nn;
        splat.halo = 0.0;
    }

    let gain = splat.amplitude * rn + splat.halo * rw;

    (gain > threshold).then_some(splat)
}

/// Builds a grid row by row, rows in parallel bands.
fn by_rows(lattice: &Lattice, fill: impl Fn(usize, &mut [f64]) + Sync) -> Grid {
    let mut out = Grid::zeros(lattice.rows, lattice.cols);
    let cols = lattice.cols;
    let band = lattice.rows.div_ceil(crate::threads()).max(1);
    let fill = &fill;
    thread::scope(|scope| {
        for (i, chunk) in out.data.chunks_mut(band * cols).enumerate() {
            scope.spawn(move || {
                for (r, row) in chunk.chunks_mut(cols).enumerate() {
                    fill(i * band + r, row);
                }
            });
        }
    });

    out
}

/// Runs `f` for every row in parallel bands and returns the results in row order.
fn by_rows_collect<T: Send>(lattice: &Lattice, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let band = lattice.rows.div_ceil(crate::threads()).max(1);
    let f = &f;
    thread::scope(|scope| {
        let handles: Vec<_> = (0..lattice.rows)
            .step_by(band)
            .map(|first| {
                scope.spawn(move || {
                    (first..(first + band).min(lattice.rows))
                        .map(f)
                        .collect::<Vec<_>>()
                })
            })
            .collect();

        handles
            .into_iter()
            .flat_map(|h| h.join().expect("row thread panicked"))
            .collect()
    })
}

/// Dot product.
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refinement_recovers_known_splats() {
        let lattice = Lattice::new(60, 120);
        let truth = vec![
            Splat::at(1.0, 1.0, 0.2, 400.0),
            Splat::at(1.8, 4.0, 0.15, -300.0),
            Splat::at(0.6, 5.5, 0.25, 200.0),
        ];
        let target = render(&truth, &lattice);
        let mut fit: Vec<Splat> = truth
            .iter()
            .map(|s| {
                let (t, l) = s.position();
                Splat::at(t + 0.05, l - 0.05, s.sigma * 1.2, s.amplitude * 0.7)
            })
            .collect();

        let history = refine(
            &mut fit,
            &target,
            &lattice,
            &(0.05..=0.5),
            (400, 0.05),
            false,
        );
        let start = history[0];
        let end = *history.last().expect("history has the final RMS");
        assert!(end < 0.01 * lattice.rms(&target), "RMS {start} -> {end}");
    }

    #[test]
    fn greedy_finds_isolated_bumps() {
        let lattice = Lattice::new(90, 180);
        let truth = vec![
            Splat::at(1.2, 1.0, 0.1, 500.0),
            Splat::at(2.0, 4.0, 0.1, -400.0),
        ];
        let target = render(&truth, &lattice);
        let found = greedy(&target, &lattice, &(0.05..=0.2), 1.0, false);
        let misfit = {
            let model = render(&found, &lattice);
            let diff = Grid {
                rows: target.rows,
                cols: target.cols,
                data: target
                    .data
                    .iter()
                    .zip(&model.data)
                    .map(|(t, m)| t - m)
                    .collect(),
            };
            lattice.rms(&diff)
        };
        assert!(
            misfit < 0.2 * lattice.rms(&target),
            "greedy left {misfit} of {}",
            lattice.rms(&target)
        );
    }
}
