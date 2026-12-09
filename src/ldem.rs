//! Reader for LOLA GDR `LDEM_*.IMG` height maps with their PDS3 `.LBL` labels.
//!
//! Only the 16-bit integer products in simple cylindrical projection covering the whole sphere
//! are accepted. Every geometry and scaling value comes from the label; the reader refuses any
//! label whose grid is not the pixel-registered global layout of [`crate::grid`].

use std::fs;
use std::io;
use std::path::Path;

use crate::grid::Grid;
use crate::real;

/// Reads `<stem>.lbl` and the image next to it into a grid of planetary radius in metres.
///
/// The image is looked up as the label path with the extension `img` (PDS serves lowercase
/// names).
///
/// # Errors
///
/// Returns an I/O error if either file cannot be read, or `InvalidData` if the label is not a
/// global, pixel-registered, 16-bit little-endian grid or the image size does not match it.
pub fn read(label_path: &Path) -> io::Result<Grid> {
    let label = Label::parse(&fs::read_to_string(label_path)?)?;
    let bytes = fs::read(label_path.with_extension("img"))?;
    if bytes.len() != label.lines * label.samples * 2 {
        return Err(invalid(
            "image size does not match LINES × LINE_SAMPLES × 2",
        ));
    }

    let data = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| f64::from(i16::from_le_bytes(*b)) * label.scale + label.offset)
        .collect();

    Ok(Grid {
        rows: label.lines,
        cols: label.samples,
        data,
    })
}

/// The label values the reader needs.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Label {
    /// Image rows (`LINES`), north to south.
    lines: usize,
    /// Image columns (`LINE_SAMPLES`), east from 0°.
    samples: usize,
    /// Metres per digital number (`SCALING_FACTOR`).
    scale: f64,
    /// Reference radius in metres added after scaling (`OFFSET`).
    offset: f64,
}

impl Label {
    /// Extracts and validates the needed keys from PDS3 label text.
    fn parse(text: &str) -> io::Result<Self> {
        let label = Self {
            lines: number(text, "LINES")?,
            samples: number(text, "LINE_SAMPLES")?,
            scale: number(text, "SCALING_FACTOR")?,
            offset: number(text, "OFFSET")?,
        };
        let expect = |key: &str, want: &str| {
            if value(text, key) == Some(want) {
                Ok(())
            } else {
                Err(invalid(&format!("{key} must be {want}")))
            }
        };
        expect("SAMPLE_TYPE", "LSB_INTEGER")?;
        expect("SAMPLE_BITS", "16")?;
        expect("MAP_PROJECTION_TYPE", "\"SIMPLE CYLINDRICAL\"")?;
        expect("MAXIMUM_LATITUDE", "90")?;
        expect("MINIMUM_LATITUDE", "-90")?;
        expect("WESTERNMOST_LONGITUDE", "0")?;
        expect("EASTERNMOST_LONGITUDE", "360")?;
        label.check_pixel_registered(text)?;

        Ok(label)
    }

    /// Checks that the projection offsets put the equator and 180° on pixel edges.
    #[expect(clippy::float_cmp, reason = "half-integer offsets are exact in f64")]
    fn check_pixel_registered(self, text: &str) -> io::Result<()> {
        let line_offset: f64 = number(text, "LINE_PROJECTION_OFFSET")?;
        let sample_offset: f64 = number(text, "SAMPLE_PROJECTION_OFFSET")?;
        if line_offset == real(self.lines) / 2.0 - 0.5
            && sample_offset == real(self.samples) / 2.0 - 0.5
        {
            Ok(())
        } else {
            Err(invalid("grid is not pixel registered"))
        }
    }
}

/// Returns the raw value of the first `KEY = value` line, without a trailing `<unit>`.
fn value<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    text.lines().find_map(|line| {
        let (k, v) = line.split_once('=')?;
        (k.trim() == key).then(|| v.split('<').next().unwrap_or(v).trim())
    })
}

/// Parses the value of `key` as a number.
fn number<T: std::str::FromStr>(text: &str, key: &str) -> io::Result<T> {
    value(text, key)
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| invalid(&format!("label key {key} missing or not a number")))
}

/// Builds an `InvalidData` error.
fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_ldem_style_label() {
        let text = "  LINES = 4\n  LINE_SAMPLES = 8\n  SAMPLE_TYPE = LSB_INTEGER\n  SAMPLE_BITS = 16\n\
            SCALING_FACTOR = 0.5\n  OFFSET = 1737400.\n MAP_PROJECTION_TYPE = \"SIMPLE CYLINDRICAL\"\n\
            MAXIMUM_LATITUDE = 90 <deg>\n MINIMUM_LATITUDE = -90 <deg>\n WESTERNMOST_LONGITUDE = 0 <deg>\n\
            EASTERNMOST_LONGITUDE = 360 <deg>\n LINE_PROJECTION_OFFSET = 1.5 <pix>\n\
            SAMPLE_PROJECTION_OFFSET = 3.5 <pix>\n";
        let label = Label::parse(text).unwrap();
        assert_eq!(
            label,
            Label {
                lines: 4,
                samples: 8,
                scale: 0.5,
                offset: 1_737_400.0
            }
        );
        assert!(Label::parse(&text.replace("1.5 <pix>", "2 <pix>")).is_err());
    }
}
