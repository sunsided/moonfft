//! Gaussian splats on the sphere: an alternative basis for the height field.
//!
//! A splat is an isotropic bump of the chord distance `d = |x − c|` between unit vectors,
//!
//! ```text
//! g(x) = a · exp(−d² / 2σ²) + b · exp(−d² / 2(Kσ)²)      d < reach, else 0
//! ```
//!
//! with centre `c` on the unit sphere, width `σ` (≈ radians for small `σ`), amplitude `a` and
//! halo amplitude `b` in metres, and `K` = [`HALO`]. With `b = 0` it is a plain Gaussian
//! ([`params`] 4 numbers); with a halo it is a difference of Gaussians that can take the
//! shape of a crater, a bowl inside a raised rim (5 numbers). Either way a model costs a few
//! numbers per splat against one per spherical-harmonic coefficient. [`fit`] places and
//! refines splats to fit a grid.
//!
//! Everything works on the pixel-registered [`Grid`] layout; [`Lattice`] caches its
//! trigonometry and finds the pixels inside a splat's cut-off without scanning the grid.

pub mod fit;
pub mod model;

use std::f64::consts::{PI, TAU};
use std::ops::Range;
use std::thread;

use crate::grid::Grid;
use crate::real;

/// Cut-off radius in units of `σ`; beyond it a splat is exactly zero (`exp(−4.5)` ≈ 1 %).
pub const CUTOFF: f64 = 3.0;

/// Width of the halo component in units of `σ`.
pub const HALO: f64 = 2.0;

/// Numbers one splat costs: 2 for the centre, 1 for the width, 1 for the amplitude, and 1
/// more with a halo.
#[must_use]
pub const fn params(halo: bool) -> usize {
    if halo { 5 } else { 4 }
}

/// One isotropic bump on the unit sphere: a Gaussian, optionally with a wider halo.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Splat {
    /// Centre; a unit vector.
    pub centre: [f64; 3],
    /// Standard deviation in chord length on the unit sphere; positive.
    pub sigma: f64,
    /// Height in metres of the narrow component, width `σ`.
    pub amplitude: f64,
    /// Height in metres of the wide component, width [`HALO`]`·σ`; 0 for a plain Gaussian.
    pub halo: f64,
}

impl Splat {
    /// Creates a splat centred at `colatitude` and east `longitude` (radians).
    #[must_use]
    pub fn at(colatitude: f64, longitude: f64, sigma: f64, amplitude: f64) -> Self {
        Self {
            centre: unit(colatitude, longitude),
            sigma,
            amplitude,
            halo: 0.0,
        }
    }

    /// Value at the unit vector `x`.
    #[must_use]
    pub fn value(&self, x: [f64; 3]) -> f64 {
        let d2 = distance2(x, self.centre);
        if d2 > self.reach().powi(2) {
            return 0.0;
        }

        let (narrow, wide) = self.kernel(d2);

        self.amplitude * narrow + self.halo * wide
    }

    /// Chord distance beyond which the splat is exactly zero: [`CUTOFF`] widths of its
    /// widest component.
    #[must_use]
    pub fn reach(&self) -> f64 {
        let widest = if self.halo == 0.0 { 1.0 } else { HALO };

        CUTOFF * widest * self.sigma
    }

    /// Unit-amplitude narrow and wide components at squared chord distance `d2`.
    #[must_use]
    pub fn kernel(&self, d2: f64) -> (f64, f64) {
        let inv = 1.0 / (2.0 * self.sigma * self.sigma);

        ((-d2 * inv).exp(), (-d2 * inv / (HALO * HALO)).exp())
    }

    /// Colatitude and east longitude of the centre, radians; longitude in `(−π, π]`.
    #[must_use]
    pub fn position(&self) -> (f64, f64) {
        let [x, y, z] = self.centre;

        (z.clamp(-1.0, 1.0).acos(), y.atan2(x))
    }
}

/// Derivatives of a scalar loss with respect to one splat's parameters.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Gradient {
    /// With respect to the centre, projected onto the tangent plane at the centre.
    pub centre: [f64; 3],
    /// With respect to `ln σ`.
    pub log_sigma: f64,
    /// With respect to the amplitude.
    pub amplitude: f64,
    /// With respect to the halo amplitude.
    pub halo: f64,
}

/// Cached geometry of a pixel-registered grid: pixel unit vectors and area weights.
#[derive(Debug, Clone)]
pub struct Lattice {
    /// Number of rows.
    pub rows: usize,
    /// Number of columns.
    pub cols: usize,
    /// `sin θ_j` per row.
    sin_t: Vec<f64>,
    /// `cos θ_j` per row.
    cos_t: Vec<f64>,
    /// `cos λ_k` per column.
    cos_l: Vec<f64>,
    /// `sin λ_k` per column.
    sin_l: Vec<f64>,
    /// Area weight of one pixel in row `j`, normalised so all pixels sum to 1.
    weight: Vec<f64>,
}

impl Lattice {
    /// Geometry of a `rows × cols` grid.
    #[must_use]
    pub fn new(rows: usize, cols: usize) -> Self {
        let grid = Grid {
            rows,
            cols,
            data: Vec::new(),
        };
        let theta: Vec<f64> = (0..rows).map(|j| grid.colatitude(j)).collect();
        let lambda: Vec<f64> = (0..cols).map(|k| grid.longitude(k)).collect();
        let total: f64 = theta.iter().map(|t| t.sin()).sum::<f64>() * real(cols);

        Self {
            rows,
            cols,
            sin_t: theta.iter().map(|t| t.sin()).collect(),
            cos_t: theta.iter().map(|t| t.cos()).collect(),
            cos_l: lambda.iter().map(|l| l.cos()).collect(),
            sin_l: lambda.iter().map(|l| l.sin()).collect(),
            weight: theta.iter().map(|t| t.sin() / total).collect(),
        }
    }

    /// Unit vector of pixel `(j, k)`.
    #[must_use]
    pub fn point(&self, j: usize, k: usize) -> [f64; 3] {
        [
            self.sin_t[j] * self.cos_l[k],
            self.sin_t[j] * self.sin_l[k],
            self.cos_t[j],
        ]
    }

    /// `sin θ_j` of row `j`: the length of a unit of longitude there.
    #[must_use]
    pub fn sin_colatitude(&self, j: usize) -> f64 {
        self.sin_t[j]
    }

    /// Area weight of one pixel in row `j`; all pixels sum to 1.
    #[must_use]
    pub fn weight(&self, j: usize) -> f64 {
        self.weight[j]
    }

    /// Width of one row in radians of colatitude.
    #[must_use]
    pub fn row_step(&self) -> f64 {
        PI / real(self.rows)
    }

    /// Area-weighted RMS of `grid`.
    #[must_use]
    pub fn rms(&self, grid: &Grid) -> f64 {
        let sum: f64 = (0..self.rows)
            .map(|j| self.weight[j] * grid.row(j).iter().map(|v| v * v).sum::<f64>())
            .sum();

        sum.sqrt()
    }

    /// Calls `f(j, k, d²)` for every pixel in rows `rows` within [`Splat::reach`] of
    /// `splat`, where `d²` is the squared chord distance to its centre.
    pub fn visit(&self, splat: &Splat, rows: Range<usize>, mut f: impl FnMut(usize, usize, f64)) {
        let cut2 = splat.reach().powi(2);
        let own = self.rows_of(splat);
        for j in rows.start.max(own.start)..rows.end.min(own.end) {
            let Some((start, count)) = self.cols_of(splat, j) else {
                continue;
            };

            for i in 0..count {
                let k = (start + i) % self.cols;
                let d2 = distance2(self.point(j, k), splat.centre);
                if d2 <= cut2 {
                    f(j, k, d2);
                }
            }
        }
    }

    /// Rows that can hold pixels within the cut-off of `splat`.
    #[must_use]
    pub fn rows_of(&self, splat: &Splat) -> Range<usize> {
        let reach = cutoff_angle(splat.reach());
        let (theta, _) = splat.position();
        let step = self.row_step();
        let first = ((theta - reach) / step - 0.5).floor().max(0.0);
        let last = ((theta + reach) / step - 0.5)
            .ceil()
            .min(real(self.rows - 1));

        to_index(first)..to_index(last) + 1
    }

    /// First column and column count (wrapping) of row `j` within the cut-off of `splat`.
    fn cols_of(&self, splat: &Splat, j: usize) -> Option<(usize, usize)> {
        let reach = cutoff_angle(splat.reach());
        let (theta, lambda) = splat.position();
        let (sin_c, cos_c) = theta.sin_cos();
        let across = self.sin_t[j] * sin_c;
        let along = reach.cos() - self.cos_t[j] * cos_c;
        if across < 1e-12 {
            return (along <= 0.0).then_some((0, self.cols));
        }

        let q = along / across;
        if q > 1.0 {
            return None;
        }

        if q <= -1.0 {
            return Some((0, self.cols));
        }

        let half = q.acos();
        let step = TAU / real(self.cols);
        let first = ((lambda - half) / step - 0.5).ceil();
        let last = ((lambda + half) / step - 0.5).floor();
        let count = last - first + 1.0;
        if count <= 0.0 {
            return None;
        }

        if count >= real(self.cols) {
            return Some((0, self.cols));
        }

        let cols = i64::try_from(self.cols).expect("column count fits i64");
        #[expect(
            clippy::cast_possible_truncation,
            reason = "first is a whole number of columns within a few turns of zero"
        )]
        let start = (first as i64).rem_euclid(cols);

        Some((
            usize::try_from(start).expect("rem_euclid is non-negative"),
            to_index(count),
        ))
    }
}

/// Sum of all `splats` sampled on `lattice`.
#[must_use]
pub fn render(splats: &[Splat], lattice: &Lattice) -> Grid {
    let mut out = Grid::zeros(lattice.rows, lattice.cols);
    let cols = lattice.cols;
    let band = lattice.rows.div_ceil(crate::threads()).max(1);

    thread::scope(|scope| {
        for (i, chunk) in out.data.chunks_mut(band * cols).enumerate() {
            scope.spawn(move || {
                let first = i * band;
                let rows = first..first + chunk.len() / cols;
                for splat in splats {
                    lattice.visit(splat, rows.clone(), |j, k, d2| {
                        let (narrow, wide) = splat.kernel(d2);
                        chunk[(j - first) * cols + k] +=
                            splat.amplitude * narrow + splat.halo * wide;
                    });
                }
            });
        }
    });

    out
}

/// Gradient of `Σ_pixels sensitivity · model` for every splat.
///
/// `sensitivity` is ∂loss/∂(model value) per pixel; for an area-weighted squared error it is
/// `2 · weight · error`.
#[must_use]
pub fn gradient(splats: &[Splat], lattice: &Lattice, sensitivity: &Grid) -> Vec<Gradient> {
    let mut out = vec![Gradient::default(); splats.len()];
    let chunk = splats.len().div_ceil(crate::threads()).max(1);

    thread::scope(|scope| {
        for (grads, splats) in out.chunks_mut(chunk).zip(splats.chunks(chunk)) {
            scope.spawn(move || {
                for (grad, splat) in grads.iter_mut().zip(splats) {
                    *grad = splat_gradient(splat, lattice, sensitivity);
                }
            });
        }
    });

    out
}

/// Gradient of `Σ sensitivity · g` for one splat `g`.
fn splat_gradient(splat: &Splat, lattice: &Lattice, sensitivity: &Grid) -> Gradient {
    let inv_var = 1.0 / (splat.sigma * splat.sigma);
    let mut grad = Gradient::default();
    lattice.visit(splat, 0..lattice.rows, |j, k, d2| {
        let s = sensitivity.data[j * lattice.cols + k];
        let x = lattice.point(j, k);
        let (narrow, wide) = splat.kernel(d2);
        let pull = s * inv_var * (splat.amplitude * narrow + splat.halo * wide / (HALO * HALO));
        grad.amplitude += s * narrow;
        grad.halo += s * wide;
        grad.log_sigma += pull * d2;
        for (g, (xi, ci)) in grad.centre.iter_mut().zip(x.iter().zip(splat.centre)) {
            *g += pull * (xi - ci);
        }
    });

    grad.centre = tangent(grad.centre, splat.centre);

    grad
}

/// Unit vector at `colatitude`, east `longitude`.
#[must_use]
pub fn unit(colatitude: f64, longitude: f64) -> [f64; 3] {
    let (st, ct) = colatitude.sin_cos();
    let (sl, cl) = longitude.sin_cos();

    [st * cl, st * sl, ct]
}

/// East and north unit vectors at the unit vector `c` (any orthonormal pair at the poles).
#[must_use]
pub fn frame(c: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let horizontal = c[0].hypot(c[1]);
    let east = if horizontal < 1e-12 {
        [0.0, 1.0, 0.0]
    } else {
        [-c[1] / horizontal, c[0] / horizontal, 0.0]
    };
    let north = cross(c, east);

    (east, north)
}

/// `v` with its component along the unit vector `c` removed.
fn tangent(v: [f64; 3], c: [f64; 3]) -> [f64; 3] {
    let along = dot(v, c);

    [
        v[0] - along * c[0],
        v[1] - along * c[1],
        v[2] - along * c[2],
    ]
}

/// Great-circle angle that corresponds to the chord length `chord`.
fn cutoff_angle(chord: f64) -> f64 {
    2.0 * (chord / 2.0).min(1.0).asin()
}

/// Squared Euclidean distance.
fn distance2(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)
}

/// Dot product.
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Cross product.
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// A non-negative whole `f64` as an index.
pub(crate) fn to_index(v: f64) -> usize {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "callers pass whole numbers clamped to a grid dimension"
    )]
    let i = v as usize;

    i
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A few splats spread over the sphere, one near the pole and one across the 0° seam.
    fn sample() -> Vec<Splat> {
        vec![
            Splat::at(1.0, 2.0, 0.15, 300.0),
            Splat::at(0.08, 0.5, 0.12, -200.0),
            Splat {
                halo: 80.0,
                ..Splat::at(2.0, 0.02, 0.1, -150.0)
            },
        ]
    }

    #[test]
    fn render_matches_direct_sum() {
        let lattice = Lattice::new(45, 90);
        let splats = sample();
        let grid = render(&splats, &lattice);
        for j in 0..lattice.rows {
            for k in 0..lattice.cols {
                let x = lattice.point(j, k);
                let direct: f64 = splats.iter().map(|s| s.value(x)).sum();
                assert!(
                    (grid.data[j * lattice.cols + k] - direct).abs() < 1e-9,
                    "({j}, {k})"
                );
            }
        }
    }

    #[test]
    fn gradient_matches_finite_differences() {
        let lattice = Lattice::new(45, 90);
        let splats = sample();
        let target = render(&[Splat::at(1.1, 1.9, 0.2, 250.0)], &lattice);
        let loss = |s: &[Splat]| -> f64 {
            let model = render(s, &lattice);
            (0..lattice.rows)
                .map(|j| {
                    let w = lattice.weight(j);
                    (0..lattice.cols)
                        .map(|k| {
                            (model.data[j * lattice.cols + k] - target.data[j * lattice.cols + k])
                                .powi(2)
                        })
                        .sum::<f64>()
                        * w
                })
                .sum()
        };

        let model = render(&splats, &lattice);
        let mut sensitivity = Grid::zeros(lattice.rows, lattice.cols);
        for j in 0..lattice.rows {
            for k in 0..lattice.cols {
                let i = j * lattice.cols + k;
                sensitivity.data[i] = 2.0 * lattice.weight(j) * (model.data[i] - target.data[i]);
            }
        }

        let grads = gradient(&splats, &lattice, &sensitivity);
        let h = 1e-6;
        for (i, grad) in grads.iter().enumerate() {
            let nudged = |f: &dyn Fn(&mut Splat)| {
                let mut s = splats.clone();
                f(&mut s[i]);
                loss(&s)
            };
            let base = loss(&splats);
            let close = |numeric: f64, analytic: f64| {
                (numeric - analytic).abs() <= 1e-4 * analytic.abs().max(1.0)
            };

            let da = (nudged(&|s| s.amplitude += h) - base) / h;
            assert!(
                close(da, grad.amplitude),
                "amplitude {i}: {da} vs {}",
                grad.amplitude
            );

            // A zero halo also shrinks the reach, so only splats with a halo have a smooth
            // derivative with respect to it.
            if splats[i].halo != 0.0 {
                let db = (nudged(&|s| s.halo += h) - base) / h;
                assert!(close(db, grad.halo), "halo {i}: {db} vs {}", grad.halo);
            }

            let ds = (nudged(&|s| s.sigma *= h.exp()) - base) / h;
            assert!(
                close(ds, grad.log_sigma),
                "log σ {i}: {ds} vs {}",
                grad.log_sigma
            );

            let (east, _) = frame(splats[i].centre);
            let shifted = |by: f64| {
                nudged(&|s| {
                    let c = s.centre;
                    let moved = [
                        c[0] + by * east[0],
                        c[1] + by * east[1],
                        c[2] + by * east[2],
                    ];
                    let n = dot(moved, moved).sqrt();
                    s.centre = [moved[0] / n, moved[1] / n, moved[2] / n];
                })
            };
            let dc = (shifted(h) - shifted(-h)) / (2.0 * h);
            let analytic = dot(grad.centre, east);
            assert!(close(dc, analytic), "centre {i}: {dc} vs {analytic}");
        }
    }
}
