//! Catalogued craters as a basis: an upper bound for any isotropic "craterlet".
//!
//! [`remove_profile`] subtracts from a field its azimuthal mean around a crater centre,
//! ring by ring out to [`REACH`] rim radii. That is the least-squares best radially
//! symmetric shape at that centre, with an unlimited number of shape parameters. A
//! parametric craterlet (centre, radius, depth, rim, freshness) can only do worse at the same
//! centre, so if this bound cannot beat other bases per value spent, no craterlet can.

use std::io;
use std::path::Path;

use crate::grid::Grid;
use crate::splat::{CUTOFF, Lattice, Splat};

/// Radius, in rim radii, out to which a crater's profile is removed: the rim and the
/// near ejecta blanket.
pub const REACH: f64 = 3.0;

/// One catalogued crater.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Crater {
    /// Latitude of the centre in degrees.
    pub lat: f64,
    /// East longitude of the centre in degrees.
    pub lon: f64,
    /// Rim diameter in metres.
    pub diameter: f64,
}

/// Reads a crater catalogue with whitespace-separated rows `ID lon° lat° diameter(m) ...`,
/// the layout of Wang & Wu (2021), LU1319373. Lines that do not start with a number (the
/// header) are skipped. Returns the craters, largest first.
///
/// # Errors
///
/// Fails if the file cannot be read or a numeric row is malformed.
pub fn read(path: &Path) -> io::Result<Vec<Crater>> {
    let text = std::fs::read_to_string(path)?;
    let mut craters = Vec::new();
    for line in text.lines() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.first().is_none_or(|f| f.parse::<u64>().is_err()) {
            continue;
        }

        let number = |i: usize| {
            fields
                .get(i)
                .and_then(|f| f.parse::<f64>().ok())
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, line.to_owned()))
        };
        craters.push(Crater {
            lon: number(1)?,
            lat: number(2)?,
            diameter: number(3)?,
        });
    }
    craters.sort_unstable_by(|a, b| b.diameter.total_cmp(&a.diameter));

    Ok(craters)
}

/// Subtracts from `field` its area-weighted mean in rings around `crater`, out to [`REACH`]
/// rim radii, one ring per grid row step. `radius` is the body radius in metres.
pub fn remove_profile(field: &mut Grid, lattice: &Lattice, crater: &Crater, radius: f64) {
    let rim = crater.diameter / 2.0 / radius;
    let ring = lattice.row_step();
    let reach = REACH * rim;
    // A splat with this width reaches exactly `reach`, so its pixel walk covers the disc.
    let disc = Splat::at(
        (90.0 - crater.lat).to_radians(),
        crater.lon.to_radians(),
        reach / CUTOFF,
        0.0,
    );
    let rings = crate::splat::to_index((reach / ring).ceil()) + 1;
    let mut sum = vec![0.0; rings];
    let mut weight = vec![0.0; rings];
    let cols = field.cols;
    let all = 0..lattice.rows;
    lattice.visit(&disc, all.clone(), |j, k, d2| {
        let i = crate::splat::to_index((d2.sqrt() / ring).floor()).min(rings - 1);
        sum[i] += lattice.weight(j) * field.data[j * cols + k];
        weight[i] += lattice.weight(j);
    });
    lattice.visit(&disc, all, |j, k, d2| {
        let i = crate::splat::to_index((d2.sqrt() / ring).floor()).min(rings - 1);
        field.data[j * cols + k] -= sum[i] / weight[i];
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn removes_a_radial_bowl_completely() {
        let (rows, cols) = (90, 180);
        let lattice = Lattice::new(rows, cols);
        let crater = Crater {
            lat: 10.0,
            lon: 40.0,
            diameter: 0.2,
        };
        let centre = Splat::at(80f64.to_radians(), 40f64.to_radians(), 1.0, 0.0).centre;
        let mut field = Grid::zeros(rows, cols);
        for j in 0..rows {
            for k in 0..cols {
                let p = lattice.point(j, k);
                let d = (0..3)
                    .map(|i| (p[i] - centre[i]).powi(2))
                    .sum::<f64>()
                    .sqrt();
                // A bowl over the first three rings, constant on each ring so that the ring
                // means reproduce it exactly.
                let i = (d / lattice.row_step()).floor();
                field.data[j * cols + k] = if i < 3.0 { -100.0 + i } else { 0.0 };
            }
        }
        remove_profile(&mut field, &lattice, &crater, 1.0);
        assert!(lattice.rms(&field) < 1e-9, "{}", lattice.rms(&field));
    }
}
