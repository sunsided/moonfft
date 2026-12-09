//! Lunar topography as a spherical-harmonic expansion.
//!
//! The Moon's radius is modelled as one 2D function of latitude `φ` and east longitude `λ`:
//!
//! ```text
//! r(φ, λ) = Σ_{l=0..L} Σ_{m=0..l} [C_lm cos mλ + S_lm sin mλ] · P̄_lm(sin φ)
//! ```
//!
//! with 4π-normalised associated Legendre functions `P̄_lm` and no Condon-Shortley phase.
//! Height is `r − REFERENCE_RADIUS`.
//!
//! ```mermaid
//! flowchart LR
//!     LDEM[ldem: LOLA grid] --> A[analysis: FFT + Fejér quadrature]
//!     A --> C[coeffs: C_lm, S_lm]
//!     C --> P[synthesis::height]
//!     C --> G[synthesis::grid]
//!     L[legendre: P̄_lm] --> A
//!     L --> P
//!     L --> G
//! ```
#![forbid(unsafe_code)]

pub mod analysis;
pub mod coeffs;
pub mod crater;
pub mod formula;
pub mod grid;
pub mod ldem;
pub mod legendre;
pub mod splat;
pub mod synthesis;
pub mod wavelet;

/// Radius of the IAU lunar reference sphere in metres; heights are measured from it.
pub const REFERENCE_RADIUS: f64 = 1_737_400.0;

/// Converts a count or index (degree, order, row, column) to f64.
///
/// Exact: every such value in this crate is far below 2^52.
#[must_use]
#[inline]
#[expect(
    clippy::cast_precision_loss,
    reason = "counts and indices here are far below 2^52"
)]
pub fn real(n: usize) -> f64 {
    n as f64
}

/// Worker threads for the row-parallel loops: every core natively, 1 where `std::thread`
/// cannot spawn (wasm32 in the browser). With 1, callers run inline without spawning.
#[must_use]
pub fn threads() -> usize {
    if cfg!(target_arch = "wasm32") {
        1
    } else {
        std::thread::available_parallelism().map_or(1, usize::from)
    }
}
