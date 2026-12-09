//! Desktop entry point: coefficients from a file, a native window.

use std::path::{Path, PathBuf};

use eframe::egui;
use moonfft::coeffs::Coeffs;
use moonfft::splat::model::Model;

/// Splat model shown as an alternative basis when present (`task splat -- … --save=…`).
const SPLAT_PATH: &str = "data/splats.bin";

/// Coefficient files tried, in order, when none is given on the command line.
const DEFAULT_PATHS: [&str; 2] = ["data/moon_1439.bin", "data/moon_719.bin"];

/// Loads the coefficients and runs the viewer window; exits with status 1 if none load.
pub fn run() -> eframe::Result {
    let coeffs = match load_coeffs() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1440.0, 900.0])
            .with_title("moonfft"),
        ..Default::default()
    };
    eframe::run_native(
        "moonfft",
        options,
        Box::new(|cc| crate::create_app(cc, coeffs, load_splats())),
    )
}

/// Loads the splat model at [`SPLAT_PATH`]; `None` (with a warning if it exists but is
/// unreadable) otherwise.
fn load_splats() -> Option<Model> {
    let path = Path::new(SPLAT_PATH);
    if !path.exists() {
        return None;
    }

    Model::load(path)
        .inspect_err(|e| eprintln!("{SPLAT_PATH}: {e}; splat basis disabled"))
        .ok()
}

/// Loads the file named on the command line, or the first default file that exists.
fn load_coeffs() -> Result<Coeffs, String> {
    let path = match std::env::args_os().nth(1) {
        Some(p) => PathBuf::from(p),
        None => DEFAULT_PATHS
            .iter()
            .map(PathBuf::from)
            .find(|p| p.exists())
            .ok_or_else(|| {
                format!(
                    "no coefficients found at {DEFAULT_PATHS:?}; run `task analyze` or pass a file"
                )
            })?,
    };

    Coeffs::load(&path).map_err(|e| format!("{}: {e}", path.display()))
}
