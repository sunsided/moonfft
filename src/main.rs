//! Command-line front end: derive, evaluate, render and validate lunar shape coefficients.

use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use moonfft::coeffs::Coeffs;
use moonfft::grid::Grid;
use moonfft::real;
use moonfft::synthesis::{self, Evaluator};
use moonfft::{REFERENCE_RADIUS, analysis, ldem, splat};

/// Result type of every subcommand.
type Res = Result<(), Box<dyn Error>>;

/// Usage text printed for unknown or malformed commands.
const USAGE: &str = "usage:
  moonfft analyze  <ldem.lbl> <lmax> <out.bin>     derive coefficients from a LOLA LDEM
  moonfft eval     <coeffs> <lat°> <lon°E>          height above 1737.4 km sphere, metres
  moonfft grid     <coeffs> <rows> <out.pgm>        render a 2:1 height map image
  moonfft compare  <coeffs> <reference>             per-degree comparison of two models
  moonfft residual <coeffs> <ldem.lbl> <lmax>...    RMS/max of LDEM minus model at each lmax
  moonfft formula  <coeffs> [lmax]                  write the series out, one term per line
  moonfft splat    <ldem.lbl> gauss|crater <L0> <steps> <gain m²>... [--save=<out>]
                   fit splats (Gaussians, or crater-shaped differences of Gaussians) to
                   the LDEM minus its degree-L0 expansion and compare parameter counts
                   with a pure spherical-harmonic fit
<coeffs> is our .bin or a pyshtools .bshc[.gz] file.";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let result = match args.as_slice() {
        ["analyze", lbl, lmax, out] => analyze(lbl, lmax.parse().unwrap_or(0), out),
        ["eval", coeffs, lat, lon] => eval(coeffs, lat, lon),
        ["grid", coeffs, rows, out] => render(coeffs, rows, out),
        ["compare", ours, reference] => compare(ours, reference),
        ["formula", coeffs] => formula(coeffs, None),
        ["formula", coeffs, lmax] => lmax
            .parse()
            .map_err(Into::into)
            .and_then(|l| formula(coeffs, Some(l))),
        ["residual", coeffs, lbl, degrees @ ..] if !degrees.is_empty() => {
            residual(coeffs, lbl, degrees)
        }
        ["splat", lbl, kernel, l0, steps, gains @ ..] if !gains.is_empty() => {
            splat(lbl, kernel, l0, steps, gains)
        }
        _ => Err(USAGE.into()),
    };
    if let Err(e) = result {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

/// Reads an LDEM and writes its expansion to degree `lmax`.
fn analyze(lbl: &str, lmax: usize, out: &str) -> Res {
    let grid = ldem::read(Path::new(lbl))?;
    if lmax == 0 || 2 * lmax >= grid.rows {
        return Err(format!(
            "lmax must be in 1..{} for a grid of {} rows",
            grid.rows / 2,
            grid.rows
        )
        .into());
    }

    let start = Instant::now();
    let coeffs = analysis::analyze(&grid, lmax);
    coeffs.save(Path::new(out))?;
    println!(
        "L={lmax} from {}×{} in {:.1?}, C00 = {:.3} m",
        grid.rows,
        grid.cols,
        start.elapsed(),
        coeffs.c[0]
    );

    Ok(())
}

/// Prints the height at one point.
fn eval(coeffs: &str, lat: &str, lon: &str) -> Res {
    let coeffs = Coeffs::load(Path::new(coeffs))?;
    let mut evaluator = Evaluator::new(coeffs);
    println!("{:.2}", evaluator.height(lat.parse()?, lon.parse()?));

    Ok(())
}

/// Renders the model as an 8-bit PGM, ±10 km mapped to black/white, longitude 0° at the left.
fn render(coeffs: &str, rows: &str, out: &str) -> Res {
    let coeffs = Coeffs::load(Path::new(coeffs))?;
    let rows: usize = rows.parse()?;
    let grid = synthesis::grid(&coeffs, rows, 2 * rows);
    let mut w = BufWriter::new(File::create(out)?);
    writeln!(w, "P5 {} {} 255", grid.cols, grid.rows)?;
    let pixels: Vec<u8> = grid
        .data
        .iter()
        .map(|r| {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "clamped to 0..=255"
            )]
            let v = (((r - REFERENCE_RADIUS) / 20_000.0 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;
            v
        })
        .collect();
    w.write_all(&pixels)?;

    Ok(w.flush()?)
}

/// Prints, per degree, both power spectra and the relative coefficient difference.
fn compare(ours: &str, reference: &str) -> Res {
    let ours = Coeffs::load(Path::new(ours))?;
    let reference = Coeffs::load(Path::new(reference))?;
    let lmax = ours.lmax.min(reference.lmax);
    let (ours, reference) = (ours.truncate(lmax), reference.truncate(lmax));
    let (p_ours, p_ref) = (ours.degree_power(), reference.degree_power());
    let p_diff = difference(&ours, &reference).degree_power();

    println!(
        "{:>5} {:>14} {:>14} {:>10}",
        "l", "rms ours (m)", "rms ref (m)", "rel diff"
    );
    for l in report_degrees(lmax) {
        println!(
            "{l:>5} {:>14.4} {:>14.4} {:>10.2e}",
            p_ours[l].sqrt(),
            p_ref[l].sqrt(),
            (p_diff[l] / p_ref[l]).sqrt()
        );
    }

    let total: f64 = p_diff.iter().sum();
    println!("RMS of model difference over sphere: {:.3} m", total.sqrt());

    Ok(())
}

/// Coefficient-wise `a − b` of two sets of equal degree.
fn difference(a: &Coeffs, b: &Coeffs) -> Coeffs {
    let sub = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x - y).collect();
    Coeffs {
        lmax: a.lmax,
        c: sub(&a.c, &b.c),
        s: sub(&a.s, &b.s),
    }
}

/// Roughly log-spaced degrees to print, always including 0 and `lmax`.
fn report_degrees(lmax: usize) -> Vec<usize> {
    let mut degrees: Vec<usize> = [
        0, 1, 2, 3, 4, 6, 10, 20, 50, 100, 200, 300, 400, 500, 700, 1000, 1400, 2000,
    ]
    .into_iter()
    .filter(|&l| l < lmax)
    .collect();
    degrees.push(lmax);
    degrees
}

/// Prints area-weighted RMS and maximum of `LDEM − model` on the LDEM's grid per truncation degree.
fn residual(coeffs: &str, lbl: &str, degrees: &[&str]) -> Res {
    let coeffs = Coeffs::load(Path::new(coeffs))?;
    let dem = ldem::read(Path::new(lbl))?;
    println!("{:>5} {:>10} {:>10}", "L", "rms (m)", "max (m)");
    for degree in degrees {
        let model = synthesis::grid(&coeffs.truncate(degree.parse()?), dem.rows, dem.cols);
        let (rms, max) = misfit(&dem, &model);
        println!("{degree:>5} {rms:>10.2} {max:>10.1}");
    }

    Ok(())
}

/// Area-weighted (by `sin θ`) RMS and maximum absolute difference of two equal-shape grids.
fn misfit(a: &Grid, b: &Grid) -> (f64, f64) {
    let (mut sum_sq, mut area, mut max) = (0.0, 0.0, 0.0_f64);
    for j in 0..a.rows {
        let weight = a.colatitude(j).sin();
        for (x, y) in a.row(j).iter().zip(b.row(j)) {
            sum_sq += weight * (x - y).powi(2);
            max = max.max((x - y).abs());
        }

        area += weight * real(a.cols);
    }

    ((sum_sq / area).sqrt(), max)
}

/// Streams the series to stdout: definition, legend, then every term up to `lmax`.
fn formula(coeffs: &str, lmax: Option<usize>) -> Res {
    let coeffs = Coeffs::load(Path::new(coeffs))?;
    let coeffs = coeffs.truncate(lmax.unwrap_or(coeffs.lmax));
    let mut out = BufWriter::new(std::io::stdout().lock());
    writeln!(
        out,
        "{}
{}

h(φ, λ) =",
        moonfft::formula::DEFINITION,
        moonfft::formula::LEGEND
    )?;
    for i in 0..moonfft::formula::term_count(coeffs.lmax) {
        writeln!(out, "  {}", moonfft::formula::term(&coeffs, i))?;
    }

    Ok(out.flush()?)
}

/// Gaussian-splat experiment: how many numbers do splats need for a given misfit, compared
/// with spherical harmonics on the same grid? `kernel` is `gauss` or `crater` (with halo).
///
/// The harmonic baseline is the exact expansion of the grid itself, truncated. Splats fit
/// what the degree-`l0` expansion leaves; each `gain` (minimum mean-squared-error reduction
/// per splat, m²) gives one model size. An argument `--save=<path>` among the gains writes
/// the last model (base and splats) for the viewer.
fn splat(lbl: &str, kernel: &str, l0: &str, steps: &str, gains: &[&str]) -> Res {
    let (save, gains): (Vec<&str>, Vec<&str>) =
        gains.iter().partition(|g| g.starts_with("--save="));
    let save = save.last().and_then(|s| s.strip_prefix("--save="));
    let (l0, steps): (usize, usize) = (l0.parse()?, steps.parse()?);
    if l0 == 0 {
        return Err("L0 must be at least 1: the widest splat is 1/L0 radians".into());
    }

    let halo = match kernel {
        "gauss" => false,
        "crater" => true,
        _ => return Err(format!("unknown kernel {kernel:?}: gauss or crater").into()),
    };
    let dem = ldem::read(Path::new(lbl))?;
    let lmax = dem.rows / 2 - 1;
    let coeffs = analysis::analyze(&dem, lmax);
    let baseline = harmonic_baseline(&dem, &coeffs, l0, lmax);

    let base = synthesis::grid(&coeffs.truncate(l0), dem.rows, dem.cols);
    let target = Grid {
        rows: dem.rows,
        cols: dem.cols,
        data: dem
            .data
            .iter()
            .zip(&base.data)
            .map(|(d, b)| d - b)
            .collect(),
    };
    let lattice = splat::Lattice::new(dem.rows, dem.cols);
    let sigma = lattice.row_step()..=1.0 / real(l0);
    println!(
        "\nsplats on the L={l0} residual (rms {:.1} m), σ {:.2}..{:.2} km, {steps} Adam steps",
        lattice.rms(&target),
        sigma.start() * REFERENCE_RADIUS / 1e3,
        sigma.end() * REFERENCE_RADIUS / 1e3,
    );
    println!(
        "{:>8} {:>8} {:>10} {:>10} {:>9} {:>8} {:>7} {:>6}",
        "gain m²", "splats", "greedy m", "adam m", "params", "SH ≈ L", "SH par", "ratio"
    );
    let mut last = Vec::new();
    for gain in &gains {
        let started = Instant::now();
        let mut splats = splat::fit::greedy(&target, &lattice, &sigma, gain.parse()?, halo);
        let fit = |splats: &mut Vec<splat::Splat>, steps| {
            splat::fit::refine(splats, &target, &lattice, &sigma, (steps, 0.02), halo)
        };
        let greedy_rms = fit(&mut splats, 0)[0];
        let rms = fit(&mut splats, steps)
            .last()
            .copied()
            .unwrap_or(greedy_rms);
        let params = (l0 + 1).pow(2) + splat::params(halo) * splats.len();
        let (degree, sh_params, ratio) = match equivalent_degree(&baseline, rms) {
            Some(l) => {
                let p = (l + 1.0).powi(2);
                (
                    format!("{l:.0}"),
                    format!("{p:.0}"),
                    format!("{:.2}", p / real(params)),
                )
            }
            None => (format!(">{lmax}"), "-".into(), "-".into()),
        };
        println!(
            "{gain:>8} {:>8} {greedy_rms:>10.2} {rms:>10.2} {params:>9} {degree:>8} {sh_params:>7} {ratio:>6}   ({:.1} s)",
            splats.len(),
            started.elapsed().as_secs_f64()
        );
        last = splats;
    }

    if let Some(path) = save {
        let model = splat::model::Model {
            base: coeffs.truncate(l0),
            splats: last,
        };
        model.save(Path::new(path))?;
        println!("saved {} splats on L={l0} to {path}", model.splats.len());
    }

    Ok(())
}

/// RMS misfit of the truncated expansion at degrees from `l0` to `lmax`, printed as a table.
fn harmonic_baseline(dem: &Grid, coeffs: &Coeffs, l0: usize, lmax: usize) -> Vec<(f64, f64)> {
    println!("harmonic baseline on the {}×{} grid", dem.rows, dem.cols);
    println!("{:>5} {:>9} {:>10}", "L", "params", "rms (m)");
    let mut degrees: Vec<usize> = (l0..lmax).step_by(10).collect();
    degrees.push(lmax);

    degrees
        .into_iter()
        .map(|l| {
            let model = synthesis::grid(&coeffs.truncate(l), dem.rows, dem.cols);
            let (rms, _) = misfit(dem, &model);
            println!("{l:>5} {:>9} {rms:>10.2}", (l + 1).pow(2));
            (real(l), rms)
        })
        .collect()
}

/// Degree at which the harmonic baseline reaches `rms`, interpolating log RMS linearly in L;
/// `None` when even the highest degree is worse (including `rms` of zero).
fn equivalent_degree(baseline: &[(f64, f64)], rms: f64) -> Option<f64> {
    if rms >= baseline.first()?.1 {
        return Some(baseline[0].0);
    }

    if rms <= 0.0 {
        return None;
    }

    baseline.windows(2).find_map(|w| {
        let ((l1, r1), (l2, r2)) = (w[0], w[1]);
        // A flat stretch (r1 == r2) cannot bracket a lower rms; skip it rather than divide by 0.
        (r1 > r2 && r1 >= rms && rms >= r2)
            .then(|| l1 + (l2 - l1) * (r1 / rms).ln() / (r1 / r2).ln())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equivalent_degree_interpolates_and_stays_finite() {
        let baseline = [(90.0, 700.0), (100.0, 700.0), (110.0, 600.0)];
        let l = equivalent_degree(&baseline, 650.0).expect("650 m lies between 700 and 600");
        assert!(l > 100.0 && l < 110.0, "{l}");
        assert_eq!(equivalent_degree(&baseline, 800.0), Some(90.0));
        assert_eq!(equivalent_degree(&baseline, 500.0), None);
        assert_eq!(equivalent_degree(&baseline, 0.0), None);
    }
}
