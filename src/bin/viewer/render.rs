//! Shared look and camera types, and the CPU renderer for the equirectangular map.
//!
//! The map colours each pixel by height (a [`Palette`]) and lights it with a Lambert term from
//! the surface normal, which comes from the terrain slopes times a vertical exaggeration.
//! Colour maths happens in linear light; rows are split across all cores. The globe uses the
//! same model on the GPU (`globe.wgsl`).

use std::f64::consts::{FRAC_PI_2, PI, TAU};
use std::thread;

use eframe::egui::{Color32, ColorImage};
use moonfft::real;

use crate::terrain::Terrain;

/// A 3-vector of f64.
type Vec3 = [f64; 3];

/// Height range of the height palettes, metres (just beyond the lunar extremes).
const HEIGHT_RANGE: (f32, f32) = (-9_200.0, 10_800.0);

/// Signed height difference in metres mapped onto the [`Palette::Difference`] ramp.
const DIFFERENCE_RANGE: (f32, f32) = (-600.0, 600.0);

/// Light that reaches surfaces facing away from the sun, as a fraction of full light.
/// `globe.wgsl` repeats this value.
const AMBIENT: f32 = 0.035;

/// Colour ramp applied to height.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Palette {
    /// Neutral greys with a faint warm tint, closest to the Moon seen by eye.
    Regolith,
    /// Deep indigo basins through teal and sand to pale highlands.
    Hypsometric,
    /// Diverging blue–white–red for signed differences over [`DIFFERENCE_RANGE`].
    Difference,
}

impl Palette {
    /// Heights in metres that the first and last colour stops sit at.
    #[must_use]
    pub fn range(self) -> (f32, f32) {
        match self {
            Self::Regolith | Self::Hypsometric => HEIGHT_RANGE,
            Self::Difference => DIFFERENCE_RANGE,
        }
    }

    /// sRGB colour stops at evenly spaced heights across [`Self::range`].
    fn stops(self) -> &'static [[u8; 3]] {
        match self {
            Self::Regolith => &[
                [28, 28, 34],
                [92, 90, 92],
                [158, 154, 148],
                [214, 208, 196],
                [246, 242, 232],
            ],
            Self::Hypsometric => &[
                [24, 22, 66],
                [40, 74, 140],
                [38, 132, 150],
                [104, 176, 132],
                [218, 206, 120],
                [214, 140, 76],
                [168, 84, 62],
                [246, 236, 224],
            ],
            Self::Difference => &[
                [40, 70, 160],
                [120, 160, 220],
                [236, 236, 232],
                [226, 140, 110],
                [170, 40, 40],
            ],
        }
    }

    /// The colour stops in linear light, for the GPU.
    #[must_use]
    pub fn linear_stops(self) -> Vec<[f32; 3]> {
        self.stops()
            .iter()
            .map(|stop| stop.map(to_linear))
            .collect()
    }

    /// Linear-light colour for a height in metres.
    fn color(self, height: f32) -> [f32; 3] {
        let stops = self.stops();
        let (low, high) = self.range();
        let t = ((height - low) / (high - low)).clamp(0.0, 1.0);
        let segments = u8::try_from(stops.len() - 1).expect("a handful of stops");
        let pos = t * f32::from(segments);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "pos is in 0..=segments"
        )]
        let lower = (pos as u8).min(segments - 1);
        let frac = pos - f32::from(lower);
        let lower = usize::from(lower);

        std::array::from_fn(|c| {
            let (lo, hi) = (to_linear(stops[lower][c]), to_linear(stops[lower + 1][c]));
            lo + (hi - lo) * frac
        })
    }
}

/// How the surface is coloured and lit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Look {
    /// Height colour ramp.
    pub palette: Palette,
    /// Vertical exaggeration of slopes for lighting; 1 is true relief.
    pub exaggeration: f32,
    /// Sun direction around the view axis (globe) or compass bearing (map), degrees.
    pub sun_azimuth: f32,
    /// Sun elevation above the image plane (globe) or horizon (map), degrees.
    pub sun_elevation: f32,
}

impl Look {
    /// Unit vector towards the sun: `(right/east, up/north, towards viewer/zenith)`.
    #[must_use]
    pub fn sun(&self) -> Vec3 {
        let (az, el) = (
            f64::from(self.sun_azimuth).to_radians(),
            f64::from(self.sun_elevation).to_radians(),
        );
        [el.cos() * az.sin(), el.cos() * az.cos(), el.sin()]
    }

    /// Lit linear colour of a terrain sample whose normal, in the sun's frame, is `normal`.
    fn shade(&self, height: f32, normal: Vec3, sun: Vec3) -> [f32; 3] {
        #[expect(clippy::cast_possible_truncation, reason = "a brightness in [0, 1]")]
        let diffuse = dot(normal, sun).max(0.0) as f32;
        let light = AMBIENT + (1.0 - AMBIENT) * diffuse;
        self.palette.color(height).map(|c| c * light)
    }

    /// Surface normal in the local `(east, north, up)` frame from exaggerated slopes.
    fn local_normal(&self, east: f32, north: f32) -> Vec3 {
        let k = f64::from(self.exaggeration);
        normalize([-k * f64::from(east), -k * f64::from(north), 1.0])
    }
}

/// Orientation and zoom of the globe camera.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct View {
    /// Longitude at the centre of the disc, radians.
    pub yaw: f64,
    /// Minus the latitude at the centre of the disc, radians, within ±π/2.
    pub pitch: f64,
    /// Disc radius as a fraction of half the image side.
    pub zoom: f64,
}

impl View {
    /// Rotation taking view vectors `(right, up, towards viewer)` to body-fixed vectors,
    /// given by its columns.
    #[must_use]
    pub fn matrix(&self) -> [Vec3; 3] {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        // Columns are the images of view x, y, z: Rz(yaw) · [ŷ ẑ x̂] · Rx(pitch).
        let x = [-sy, cy, 0.0];
        let y = [cy * sp, sy * sp, cp];
        let z = [cy * cp, sy * cp, -sp];
        [x, y, z]
    }

    /// Latitude and longitude in radians under image position `(u, v) ∈ [−1, 1]²` (v up).
    #[must_use]
    pub fn pick(&self, u: f64, v: f64) -> Option<(f64, f64)> {
        let (u, v) = (u / self.zoom, v / self.zoom);
        let z2 = 1.0 - u * u - v * v;
        if z2 < 0.0 {
            return None;
        }

        let body = apply(self.matrix(), [u, v, z2.sqrt()]);

        Some((
            body[2].clamp(-1.0, 1.0).asin(),
            body[1].atan2(body[0]).rem_euclid(TAU),
        ))
    }
}

/// Shades the whole terrain as an equirectangular map, 0°E at the left edge, north up.
#[must_use]
pub fn map(terrain: &Terrain, look: &Look, cols: usize) -> ColorImage {
    let rows = cols / 2;
    let sun = look.sun();
    let pixels = par_rows(cols, rows, |x, y| {
        let lat = FRAC_PI_2 - (real(y) + 0.5) * PI / real(rows);
        let lon = (real(x) + 0.5) * TAU / real(cols);
        let s = terrain.sample(lat, lon);
        to_srgb(look.shade(s.height, look.local_normal(s.east, s.north), sun))
    });

    ColorImage::new([cols, rows], pixels)
}

/// Evaluates `pixel(x, y)` for a `width × height` image, splitting rows across cores.
fn par_rows(
    width: usize,
    height: usize,
    pixel: impl Fn(usize, usize) -> Color32 + Sync,
) -> Vec<Color32> {
    let mut out = vec![Color32::BLACK; width * height];
    let threads = moonfft::threads();
    let rows_per = height.div_ceil(threads).max(1);
    if threads == 1 {
        for (j, px) in out.iter_mut().enumerate() {
            *px = pixel(j % width, j / width);
        }

        return out;
    }

    thread::scope(|scope| {
        for (i, chunk) in out.chunks_mut(rows_per * width).enumerate() {
            let pixel = &pixel;
            scope.spawn(move || {
                for (j, px) in chunk.iter_mut().enumerate() {
                    *px = pixel(j % width, i * rows_per + j / width);
                }
            });
        }
    });

    out
}

/// sRGB byte to linear light (gamma 2.2 approximation).
fn to_linear(c: u8) -> f32 {
    (f32::from(c) / 255.0).powf(2.2)
}

/// Linear light to an opaque sRGB colour (gamma 2.2 approximation).
fn to_srgb(c: [f32; 3]) -> Color32 {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped to 0..=255"
    )]
    let byte = |v: f32| (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0 + 0.5) as u8;
    Color32::from_rgb(byte(c[0]), byte(c[1]), byte(c[2]))
}

/// `m · v` for a matrix given by its columns.
fn apply(m: [Vec3; 3], v: Vec3) -> Vec3 {
    add3(
        add3(scale(m[0], v[0]), scale(m[1], v[1])),
        scale(m[2], v[2]),
    )
}

/// Dot product.
fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Component-wise sum.
fn add3(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// Scalar multiple.
fn scale(a: Vec3, k: f64) -> Vec3 {
    a.map(|x| x * k)
}

/// Unit vector along `a`.
fn normalize(a: Vec3) -> Vec3 {
    scale(a, 1.0 / dot(a, a).sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn view_centre_is_yaw_and_minus_pitch() {
        let view = View {
            yaw: 1.0,
            pitch: -0.4,
            zoom: 1.0,
        };
        let (lat, lon) = view.pick(0.0, 0.0).unwrap();
        assert!((lat - 0.4).abs() < 1e-12 && (lon - 1.0).abs() < 1e-12);
        let (lat_up, _) = view.pick(0.0, 0.5).unwrap();
        assert!(lat_up > lat, "up on screen is north");
        let (_, lon_right) = view.pick(0.5, 0.0).unwrap();
        assert!(lon_right > lon, "right on screen is east");
    }
}
