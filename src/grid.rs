//! Pixel-registered equiangular latitude/longitude grid, the layout of the LOLA LDEM products.
//!
//! Row `j` of `rows` sits at colatitude `θ_j = (j + ½)·π/rows` (row 0 is the northernmost),
//! column `k` of `cols` at east longitude `λ_k = (k + ½)·2π/cols`. These row positions are
//! exactly the nodes of Fejér's first quadrature rule, see [`crate::analysis`].

use crate::real;

/// Samples of a scalar field on the pixel-registered grid, row-major, north to south.
#[derive(Debug, Clone, PartialEq)]
pub struct Grid {
    /// Number of latitude rows; at least 1.
    pub rows: usize,
    /// Number of longitude columns per row; at least 1.
    pub cols: usize,
    /// `rows * cols` samples, row-major. Units are the caller's (metres of radius in practice).
    pub data: Vec<f64>,
}

impl Grid {
    /// Creates a zero-filled grid.
    #[must_use]
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    /// Returns the samples of row `j`.
    ///
    /// # Panics
    ///
    /// Panics if `j >= rows`.
    #[must_use]
    pub fn row(&self, j: usize) -> &[f64] {
        &self.data[j * self.cols..(j + 1) * self.cols]
    }

    /// Colatitude of row `j` in radians.
    #[must_use]
    pub fn colatitude(&self, j: usize) -> f64 {
        (real(j) + 0.5) * std::f64::consts::PI / real(self.rows)
    }

    /// East longitude of column `k` in radians.
    #[must_use]
    pub fn longitude(&self, k: usize) -> f64 {
        (real(k) + 0.5) * std::f64::consts::TAU / real(self.cols)
    }

    /// Bilinear interpolation at `colatitude` and east `longitude` (radians): periodic in
    /// longitude, clamped to the outermost rows towards the poles.
    #[must_use]
    pub fn sample(&self, colatitude: f64, longitude: f64) -> f64 {
        use std::f64::consts::{PI, TAU};

        let (rows, cols) = (real(self.rows), real(self.cols));
        let y = (colatitude / PI * rows - 0.5).clamp(0.0, rows - 1.0);
        let x = (longitude.rem_euclid(TAU) / TAU * cols - 0.5).rem_euclid(cols);
        let (y0, x0) = (y.floor(), x.floor());
        let (ty, tx) = (y - y0, x - x0);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "both are whole non-negative numbers; x0 can equal cols after rounding, which the modulo wraps to column 0"
        )]
        let (j0, k0) = (y0 as usize, x0 as usize % self.cols);
        let (j1, k1) = ((j0 + 1).min(self.rows - 1), (k0 + 1) % self.cols);
        let at = |j: usize, k: usize| self.data[j * self.cols + k];

        (1.0 - ty) * ((1.0 - tx) * at(j0, k0) + tx * at(j0, k1))
            + ty * ((1.0 - tx) * at(j1, k0) + tx * at(j1, k1))
    }
}
