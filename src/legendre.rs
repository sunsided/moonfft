//! 4π-normalised associated Legendre functions `P̄_lm`, without Condon-Shortley phase.
//!
//! Uses the modified forward column recursion of Holmes & Featherstone (2002, J. Geodesy 76):
//! each column `m` starts at the sectoral value divided by `u^m` and scaled by `1e-280`, runs the
//! three-term recursion in `l`, and multiplies by `u^m · 1e280` at the end. This keeps values
//! out of the f64 underflow range near the poles.
//!
//! shortcut: f64 recursion with 1e280 scaling is accurate to L≈2700; switch to X-numbers
//! (Fukushima 2012) before running L=2879 or L=5759.
//!
//! Tables are stored m-major (see [`index`]) so every column is contiguous.

use crate::real;

/// Scale applied to the sectoral seeds to keep the column recursion away from underflow.
const SCALE: f64 = 1e-280;

/// Position of `(l, m)` in an m-major triangular table of maximum degree `lmax`.
///
/// Column `m` holds `l = m..=lmax` contiguously and starts at `m·(lmax+1) − m(m−1)/2`.
#[must_use]
#[inline]
pub fn index(lmax: usize, l: usize, m: usize) -> usize {
    column_start(lmax, m) + (l - m)
}

/// Offset of the first entry (`l = m`) of column `m` in an m-major table.
#[must_use]
#[inline]
pub fn column_start(lmax: usize, m: usize) -> usize {
    m * (lmax + 1) - m * m.saturating_sub(1) / 2
}

/// Number of `(l, m)` pairs with `0 ≤ m ≤ l ≤ lmax`.
#[must_use]
pub fn table_len(lmax: usize) -> usize {
    (lmax + 1) * (lmax + 2) / 2
}

/// Precomputed recursion constants for one maximum degree; reusable across colatitudes.
#[derive(Debug, Clone)]
pub struct Legendre {
    /// Maximum degree `L`.
    lmax: usize,
    /// `a_lm = √((2l−1)(2l+1) / ((l−m)(l+m)))`, m-major, unused at `l = m`.
    a: Vec<f64>,
    /// `b_lm = √((2l+1)(l+m−1)(l−m−1) / ((l−m)(l+m)(2l−3)))`, m-major, unused at `l = m`.
    b: Vec<f64>,
    /// Sectoral seeds `P̄_mm / u^m`, scaled by [`SCALE`], one per `m`.
    sectoral: Vec<f64>,
}

impl Legendre {
    /// Precomputes recursion constants up to degree `lmax`.
    #[must_use]
    pub fn new(lmax: usize) -> Self {
        let mut a = vec![0.0; table_len(lmax)];
        let mut b = vec![0.0; table_len(lmax)];
        for m in 0..=lmax {
            for l in m + 1..=lmax {
                let (lf, mf) = (real(l), real(m));
                let i = index(lmax, l, m);
                a[i] = ((2.0 * lf - 1.0) * (2.0 * lf + 1.0) / ((lf - mf) * (lf + mf))).sqrt();
                b[i] = if l == m + 1 {
                    0.0
                } else {
                    ((2.0 * lf + 1.0) * (lf + mf - 1.0) * (lf - mf - 1.0)
                        / ((lf - mf) * (lf + mf) * (2.0 * lf - 3.0)))
                        .sqrt()
                };
            }
        }

        Self {
            lmax,
            a,
            b,
            sectoral: sectoral_seeds(lmax),
        }
    }

    /// Maximum degree of the tables this produces.
    #[must_use]
    pub fn lmax(&self) -> usize {
        self.lmax
    }

    /// Fills `out` (m-major, length [`table_len`]) with `P̄_lm(cos θ)` for colatitude `θ`.
    ///
    /// `t = cos θ`, `u = sin θ ≥ 0`. Values too small for f64 come out as `0.0`.
    ///
    /// # Panics
    ///
    /// Panics if `out` is shorter than `table_len(lmax)`.
    pub fn fill(&self, t: f64, u: f64, out: &mut [f64]) {
        let mut u_pow = 1.0 / SCALE;
        for m in 0..=self.lmax {
            let start = column_start(self.lmax, m);
            let len = self.lmax - m + 1;
            self.fill_column(m, t, &mut out[start..start + len]);
            for v in &mut out[start..start + len] {
                *v *= u_pow;
            }

            u_pow *= u;
        }
    }

    /// Runs the scaled three-term recursion in `l` for column `m` into `col` (`l = m..=lmax`).
    fn fill_column(&self, m: usize, t: f64, col: &mut [f64]) {
        let start = column_start(self.lmax, m);
        col[0] = self.sectoral[m];
        if col.len() > 1 {
            col[1] = self.a[start + 1] * t * col[0];
        }

        for i in 2..col.len() {
            col[i] = self.a[start + i] * t * col[i - 1] - self.b[start + i] * col[i - 2];
        }
    }
}

/// Computes `P̄_mm / u^m · SCALE` for `m = 0..=lmax`.
fn sectoral_seeds(lmax: usize) -> Vec<f64> {
    let mut seeds = Vec::with_capacity(lmax + 1);
    seeds.push(SCALE);
    if lmax >= 1 {
        seeds.push(3f64.sqrt() * SCALE);
    }

    for m in 2..=lmax {
        let mf = real(m);
        seeds.push(seeds[m - 1] * ((2.0 * mf + 1.0) / (2.0 * mf)).sqrt());
    }

    seeds
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Evaluates a full table at colatitude `theta`.
    fn table(lmax: usize, theta: f64) -> Vec<f64> {
        let mut out = vec![0.0; table_len(lmax)];
        Legendre::new(lmax).fill(theta.cos(), theta.sin(), &mut out);
        out
    }

    #[test]
    fn index_is_dense_and_m_major() {
        let lmax = 7;
        let mut expected = 0;
        for m in 0..=lmax {
            for l in m..=lmax {
                assert_eq!(index(lmax, l, m), expected);
                expected += 1;
            }
        }

        assert_eq!(expected, table_len(lmax));
    }

    #[test]
    fn matches_closed_forms_up_to_degree_three() {
        let theta: f64 = 0.7;
        let (t, u) = (theta.cos(), theta.sin());
        let p = table(3, theta);
        let s = |x: f64| x.sqrt();
        let expected = [
            (0, 0, 1.0),
            (1, 0, s(3.0) * t),
            (1, 1, s(3.0) * u),
            (2, 0, s(5.0) * 0.5 * (3.0 * t * t - 1.0)),
            (2, 1, s(15.0) * t * u),
            (2, 2, s(15.0) / 2.0 * u * u),
            (3, 0, s(7.0) * 0.5 * (5.0 * t * t * t - 3.0 * t)),
            (3, 1, s(42.0) / 4.0 * u * (5.0 * t * t - 1.0)),
            (3, 2, s(105.0) / 2.0 * t * u * u),
            (3, 3, s(70.0) / 4.0 * u * u * u),
        ];
        for (l, m, v) in expected {
            assert!((p[index(3, l, m)] - v).abs() < 1e-14, "P̄_{l}{m}");
        }
    }

    #[test]
    fn addition_theorem_holds_at_high_degree() {
        // Σ_m P̄_lm² = 2l+1 at every colatitude for 4π-normalised functions.
        let lmax = 2000;
        for theta in [1e-3, 0.3, 1.2, std::f64::consts::FRAC_PI_2, 2.9] {
            let p = table(lmax, theta);
            for l in [0, 1, 17, 500, 1439, 2000] {
                let sum: f64 = (0..=l).map(|m| p[index(lmax, l, m)].powi(2)).sum();
                let want = 2.0 * real(l) + 1.0;
                assert!(
                    (sum - want).abs() / want < 1e-10,
                    "l={l} θ={theta}: {sum} vs {want}"
                );
            }
        }
    }
}
