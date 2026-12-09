//! The model written out term by term.
//!
//! ```text
//! h(φ, λ) = Σ_l Σ_m [C_lm cos mλ + S_lm sin mλ] · P̄_lm(sin φ) − 1 737 400 m
//! ```
//!
//! Terms are numbered degree by degree: degree `l` holds `2l + 1` terms
//! (`C_l0`, then `C_lm`, `S_lm` for `m = 1..=l`), so degree `l` starts at term `l²` and a model
//! of degree `L` has `(L + 1)²` terms. [`term`] computes any one of them directly, which lets a
//! reader page through hundreds of thousands of terms without building the text.

use std::fmt;

use crate::REFERENCE_RADIUS;
use crate::coeffs::Coeffs;

/// The closed form every term belongs to, for headers.
pub const DEFINITION: &str = "h(φ, λ) = Σₗ Σₘ [Cₗₘ cos mλ + Sₗₘ sin mλ] · P̄ₗₘ(sin φ) − 1 737 400 m";

/// One line explaining the symbols, for headers.
pub const LEGEND: &str = "φ latitude, λ east longitude; P̄ₗₘ 4π-normalised associated Legendre \
                          functions without Condon–Shortley phase; coefficients in metres";

/// Which longitude harmonic a term multiplies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Harmonic {
    /// `cos mλ` (with `C_lm`).
    Cos,
    /// `sin mλ` (with `S_lm`).
    Sin,
}

/// One term `value · P̄_lm(sin φ) · cos/sin(mλ)` of the series.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Term {
    /// Degree `l`.
    pub l: usize,
    /// Order `m ≤ l`.
    pub m: usize,
    /// Longitude factor.
    pub harmonic: Harmonic,
    /// Coefficient in metres; for `l = m = 0` the reference radius is already subtracted.
    pub value: f64,
}

/// Number of terms in a model of degree `lmax`: `(lmax + 1)²`.
#[must_use]
pub fn term_count(lmax: usize) -> usize {
    (lmax + 1) * (lmax + 1)
}

/// Term number `index` of `coeffs` (see the module docs for the order).
///
/// # Panics
///
/// Panics if `index >= term_count(coeffs.lmax)`.
#[must_use]
pub fn term(coeffs: &Coeffs, index: usize) -> Term {
    assert!(
        index < term_count(coeffs.lmax),
        "term {index} beyond degree {}",
        coeffs.lmax
    );
    let l = index.isqrt();
    let k = index - l * l;
    let (m, harmonic) = if k == 0 {
        (0, Harmonic::Cos)
    } else {
        (
            k.div_ceil(2),
            if k % 2 == 1 {
                Harmonic::Cos
            } else {
                Harmonic::Sin
            },
        )
    };
    let (cos_coeff, sin_coeff) = coeffs.get(l, m);
    let value = match harmonic {
        Harmonic::Cos if l == 0 => cos_coeff - REFERENCE_RADIUS,
        Harmonic::Cos => cos_coeff,
        Harmonic::Sin => sin_coeff,
    };

    Term {
        l,
        m,
        harmonic,
        value,
    }
}

impl fmt::Display for Term {
    /// Writes e.g. `+ 1.0247e3 · P̄₁₂,₃(sin φ) · sin 3λ`, with the coefficient printed to full
    /// (shortest round-trip) precision.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let sign = if self.value.is_sign_negative() {
            '−'
        } else {
            '+'
        };
        write!(
            f,
            "{sign} {:e} · P̄{},{}(sin φ)",
            self.value.abs(),
            subscript(self.l),
            subscript(self.m)
        )?;
        let name = match self.harmonic {
            Harmonic::Cos => "cos",
            Harmonic::Sin => "sin",
        };
        match self.m {
            0 => Ok(()),
            1 => write!(f, " · {name} λ"),
            m => write!(f, " · {name} {m}λ"),
        }
    }
}

/// `n` in Unicode subscript digits.
fn subscript(n: usize) -> String {
    n.to_string()
        .chars()
        .map(|d| char::from_u32(0x2080 + d.to_digit(10).unwrap_or(0)).unwrap_or('?'))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terms_cover_every_coefficient_once_in_order() {
        let lmax = 4;
        let mut seen = Vec::new();
        for i in 0..term_count(lmax) {
            let t = term(&Coeffs::zeros(lmax), i);
            seen.push((t.l, t.m, t.harmonic));
        }

        let mut expected = Vec::new();
        for l in 0..=lmax {
            expected.push((l, 0, Harmonic::Cos));
            for m in 1..=l {
                expected.push((l, m, Harmonic::Cos));
                expected.push((l, m, Harmonic::Sin));
            }
        }

        assert_eq!(seen, expected);
    }

    #[test]
    fn displays_like_a_formula() {
        let mut c = Coeffs::zeros(12);
        c.set(12, 3, 0.0, -1024.7);
        c.set(0, 0, REFERENCE_RADIUS - 248.5, 0.0);
        let sin_term = term(&c, 12 * 12 + 6);
        assert_eq!(sin_term.to_string(), "− 1.0247e3 · P̄₁₂,₃(sin φ) · sin 3λ");
        assert_eq!(term(&c, 0).to_string(), "− 2.485e2 · P̄₀,₀(sin φ)");
    }
}
