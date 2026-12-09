//! Spherical-harmonic coefficient sets and their file formats.
//!
//! Two formats are read:
//! - our own `MOONSH1` file (magic, `lmax` as u32 LE, then `C` and `S` as f64 LE, m-major);
//! - pyshtools `bshc` (optionally gzip-compressed), as used by the published reference models:
//!   f64 LE `lmin, lmax`, then all `C_lm` in l-major order `l(l+1)/2 + m`, then all `S_lm`.

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use flate2::read::GzDecoder;

use crate::legendre::{index, table_len};

/// First bytes of every gzip stream.
const GZIP_MAGIC: [u8; 2] = [0x1f, 0x8b];

/// Magic bytes at the start of our coefficient files.
const MAGIC: &[u8; 7] = b"MOONSH1";

/// Real 4π-normalised spherical-harmonic coefficients of the lunar radius, in metres.
#[derive(Debug, Clone, PartialEq)]
pub struct Coeffs {
    /// Maximum degree `L`.
    pub lmax: usize,
    /// Cosine coefficients `C_lm`, m-major (see [`crate::legendre::index`]).
    pub c: Vec<f64>,
    /// Sine coefficients `S_lm`, m-major; `S_l0` is always zero.
    pub s: Vec<f64>,
}

impl Coeffs {
    /// Creates an all-zero set of maximum degree `lmax`.
    #[must_use]
    pub fn zeros(lmax: usize) -> Self {
        Self {
            lmax,
            c: vec![0.0; table_len(lmax)],
            s: vec![0.0; table_len(lmax)],
        }
    }

    /// Returns `(C_lm, S_lm)`.
    ///
    /// # Panics
    ///
    /// Panics unless `m ≤ l ≤ lmax`.
    #[must_use]
    pub fn get(&self, l: usize, m: usize) -> (f64, f64) {
        let i = index(self.lmax, l, m);
        (self.c[i], self.s[i])
    }

    /// Sets `(C_lm, S_lm)`.
    ///
    /// # Panics
    ///
    /// Panics unless `m ≤ l ≤ lmax`.
    pub fn set(&mut self, l: usize, m: usize, cos: f64, sin: f64) {
        let i = index(self.lmax, l, m);
        self.c[i] = cos;
        self.s[i] = sin;
    }

    /// Returns a copy truncated to degree `lmax` (or unchanged if already at most that).
    #[must_use]
    pub fn truncate(&self, lmax: usize) -> Self {
        let lmax = lmax.min(self.lmax);
        let mut out = Self::zeros(lmax);
        for m in 0..=lmax {
            for l in m..=lmax {
                let (c, s) = self.get(l, m);
                out.set(l, m, c, s);
            }
        }

        out
    }

    /// Power per degree, `Σ_m (C_lm² + S_lm²)`: the mean square of the degree-`l` part over
    /// the sphere, in m².
    #[must_use]
    pub fn degree_power(&self) -> Vec<f64> {
        let mut power = vec![0.0; self.lmax + 1];
        for m in 0..=self.lmax {
            for (l, p) in power.iter_mut().enumerate().skip(m) {
                let (c, s) = self.get(l, m);
                *p += c * c + s * s;
            }
        }

        power
    }

    /// Writes the set in our `MOONSH1` format.
    ///
    /// # Errors
    ///
    /// Returns any I/O error from creating or writing `path`.
    ///
    /// # Panics
    ///
    /// Panics if `lmax` does not fit in a u32.
    pub fn save(&self, path: &Path) -> io::Result<()> {
        let mut w = BufWriter::new(File::create(path)?);
        w.write_all(&self.to_bytes())?;

        w.flush()
    }

    /// The file contents [`Self::save`] writes: magic, `lmax` as u32, then all `C`, then all
    /// `S`, little-endian.
    ///
    /// # Panics
    ///
    /// Panics if `lmax` does not fit a u32.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(MAGIC.len() + 4 + 8 * (self.c.len() + self.s.len()));
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(
            &u32::try_from(self.lmax)
                .expect("lmax fits u32")
                .to_le_bytes(),
        );
        for v in self.c.iter().chain(&self.s) {
            out.extend_from_slice(&v.to_le_bytes());
        }

        out
    }

    /// Reads a file in our `MOONSH1` format, or a pyshtools `bshc` file (gzipped or not).
    ///
    /// # Errors
    ///
    /// Returns an I/O error if the file cannot be read, or `InvalidData` if its length does not
    /// match the header.
    pub fn load(path: &Path) -> io::Result<Self> {
        let mut bytes = Vec::new();
        BufReader::new(File::open(path)?).read_to_end(&mut bytes)?;
        Self::from_bytes(&bytes)
    }

    /// Parses the contents of a coefficient file (see [`Self::load`]); gzip is detected by its
    /// magic bytes.
    ///
    /// # Errors
    ///
    /// Returns `InvalidData` if the gzip stream is corrupt or the length does not match the
    /// header.
    pub fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        if bytes.starts_with(&GZIP_MAGIC) {
            let mut raw = Vec::new();
            GzDecoder::new(bytes).read_to_end(&mut raw)?;
            return Self::from_bytes(&raw);
        }

        if bytes.starts_with(MAGIC) {
            from_moonsh(bytes)
        } else {
            from_bshc(bytes)
        }
    }
}

/// Decodes little-endian f64 values.
fn f64s(bytes: &[u8]) -> Vec<f64> {
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| f64::from_le_bytes(*b))
        .collect()
}

/// Builds an `InvalidData` error.
fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

/// Parses our `MOONSH1` format.
fn from_moonsh(bytes: &[u8]) -> io::Result<Coeffs> {
    let header = MAGIC.len() + 4;
    let lmax_bytes = bytes
        .get(MAGIC.len()..header)
        .ok_or_else(|| invalid("short header"))?;
    let lmax = u32::from_le_bytes(lmax_bytes.try_into().expect("4 bytes")) as usize;
    let n = table_len(lmax);
    if bytes.len() != header + 16 * n {
        return Err(invalid("MOONSH1 length does not match lmax"));
    }

    let mut values = f64s(&bytes[header..]);
    let s = values.split_off(n);

    Ok(Coeffs { lmax, c: values, s })
}

/// Parses pyshtools `bshc`: `lmin, lmax`, then `C` and `S` blocks in l-major order.
fn from_bshc(bytes: &[u8]) -> io::Result<Coeffs> {
    let values = f64s(bytes);
    let (Some(&lmin), Some(&lmax)) = (values.first(), values.get(1)) else {
        return Err(invalid("short bshc header"));
    };
    if lmin != 0.0 || lmax.fract() != 0.0 || !(0.0..1e5).contains(&lmax) {
        return Err(invalid("bshc header must be lmin=0 and an integral lmax"));
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "checked above"
    )]
    let lmax = lmax as usize;
    let n = table_len(lmax);
    if values.len() != 2 + 2 * n {
        return Err(invalid("bshc length does not match lmax"));
    }

    let mut out = Coeffs::zeros(lmax);
    for l in 0..=lmax {
        for m in 0..=l {
            let k = l * (l + 1) / 2 + m;
            out.set(l, m, values[2 + k], values[2 + n + k]);
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moonsh_round_trip() {
        let mut c = Coeffs::zeros(5);
        c.set(3, 2, 1.5, -2.5);
        c.set(0, 0, 1_737_000.0, 0.0);
        let path = std::env::temp_dir().join(format!("moonsh-{}.bin", std::process::id()));
        c.save(&path).unwrap();
        let back = Coeffs::load(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(back, c);
    }

    #[test]
    fn bshc_ordering() {
        // lmax = 1: C00 C10 C11, then S00 S10 S11.
        let raw: Vec<u8> = [0.0, 1.0, 10.0, 11.0, 12.0, 0.0, 0.0, 13.0]
            .iter()
            .flat_map(|v: &f64| v.to_le_bytes())
            .collect();
        let c = from_bshc(&raw).unwrap();
        assert_eq!(c.get(0, 0), (10.0, 0.0));
        assert_eq!(c.get(1, 0), (11.0, 0.0));
        assert_eq!(c.get(1, 1), (12.0, 13.0));
    }
}
