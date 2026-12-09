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
use moonfft::wavelet::{self, Ranking, Wavelet};
use moonfft::{REFERENCE_RADIUS, analysis, crater, ldem, splat};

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
  moonfft wavelet  <ldem.lbl> haar|cdf97 <L0> <levels> <kept>... [--save=<out>]
                   keep the largest wavelet coefficients (and, for comparison, the
                   largest harmonic coefficients) of the same residual
  moonfft craters  <ldem.lbl> <catalogue.txt> <L0> <count>...
                   remove the best radial profile around the largest catalogued
                   craters: an upper bound for any isotropic crater-shaped basis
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
        ["wavelet", lbl, family, l0, levels, kept @ ..] if !kept.is_empty() => {
            wavelet(lbl, family, l0, levels, kept)
        }
        ["craters", lbl, catalogue, l0, counts @ ..] if !counts.is_empty() => {
            craters(lbl, catalogue, l0, counts)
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

    let target = detail(&dem, &coeffs, l0);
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
        let (degree, sh_params, ratio) = equivalent(&baseline, rms, real(params), lmax);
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

/// Wavelet experiment: how many coefficients does a k-term wavelet approximation need for a
/// given misfit, compared with spherical harmonics on the same grid? `family` is `haar` or
/// `cdf97`.
///
/// Like [`splat`], it approximates what the degree-`l0` expansion leaves. Each `kept` count
/// gives one row. A kept coefficient costs its value plus its position. The position cost
/// is the entropy of the keep/drop mask, `N·H(k/N)` bits, given in 32-bit values. The second
/// table keeps the largest harmonic coefficients above `l0` instead of truncating by degree,
/// which separates the gain of choosing coefficients from the gain of a local basis.
fn wavelet(lbl: &str, family: &str, l0: &str, levels: &str, kept: &[&str]) -> Res {
    let (l0, levels): (usize, usize) = (l0.parse()?, levels.parse()?);
    let family = match family {
        "haar" => Wavelet::Haar,
        "cdf97" => Wavelet::Cdf97,
        _ => return Err(format!("unknown wavelet {family:?}: haar or cdf97").into()),
    };
    let (save, kept): (Vec<&str>, Vec<&str>) = kept.iter().partition(|k| k.starts_with("--save="));
    let save = save.last().and_then(|s| s.strip_prefix("--save="));
    let kept = kept
        .iter()
        .map(|k| k.parse())
        .collect::<Result<Vec<usize>, _>>()?;
    let dem = ldem::read(Path::new(lbl))?;
    let block = 1 << levels;
    if !dem.rows.is_multiple_of(block) || !dem.cols.is_multiple_of(block) || dem.rows < 2 * block {
        return Err(format!(
            "a {}×{} grid cannot take {levels} levels",
            dem.rows, dem.cols
        )
        .into());
    }

    let lmax = dem.rows / 2 - 1;
    let coeffs = analysis::analyze(&dem, lmax);
    let baseline = harmonic_baseline(&dem, &coeffs, l0, lmax);
    let target = detail(&dem, &coeffs, l0);
    let lattice = splat::Lattice::new(dem.rows, dem.cols);
    let base = real((l0 + 1).pow(2));

    let mut transformed = target.clone();
    family.forward(&mut transformed, levels);
    let ranking = Ranking::new(&transformed, family, levels);
    let total = transformed.data.len();
    println!(
        "\n{family:?} wavelets, {levels} levels, on the L={l0} residual (rms {:.1} m), {total} coefficients",
        lattice.rms(&target)
    );
    let approximate = |k: usize| {
        let mut approx = ranking.keep(&transformed, k);
        family.inverse(&mut approx, levels);
        approx
    };
    sparse_table(
        &target,
        &lattice,
        &baseline,
        lmax,
        base,
        total,
        &kept,
        approximate,
    );
    if let (Some(path), Some(&k)) = (save, kept.last()) {
        let model = wavelet::model::Model::new(
            coeffs.truncate(l0),
            family,
            levels,
            ranking.keep(&transformed, k),
        );
        model.save(Path::new(path))?;
        println!(
            "saved {} coefficients on L={l0} to {path}",
            model.kept.len()
        );
    }

    // Every C_lm and S_lm with l > l0 (S_l0 is identically 0 and not counted).
    let mut terms: Vec<(f64, usize, usize, bool)> = (l0 + 1..=lmax)
        .flat_map(|l| (0..=l).map(move |m| (l, m)))
        .flat_map(|(l, m)| {
            let (c, s) = coeffs.get(l, m);
            let sine = (m > 0).then_some((s * s, l, m, true));
            std::iter::once((c * c, l, m, false)).chain(sine)
        })
        .collect();
    terms.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    println!(
        "\nlargest harmonic coefficients above L={l0}, {} candidates",
        terms.len()
    );
    let approximate = |k: usize| {
        let mut sparse = moonfft::coeffs::Coeffs::zeros(lmax);
        for &(_, l, m, sine) in terms.iter().take(k) {
            let (c, s) = coeffs.get(l, m);
            let (old_c, old_s) = sparse.get(l, m);
            if sine {
                sparse.set(l, m, old_c, s);
            } else {
                sparse.set(l, m, c, old_s);
            }
        }
        synthesis::grid(&sparse, dem.rows, dem.cols)
    };
    sparse_table(
        &target,
        &lattice,
        &baseline,
        lmax,
        base,
        terms.len(),
        &kept,
        approximate,
    );

    Ok(())
}

/// Craterlet bound: removes the least-squares radial profile around the `count` largest
/// craters of `catalogue` (see [`crater::remove_profile`]) from what the degree-`l0`
/// expansion leaves, and charges 5 values per crater, the price of a parametric craterlet
/// with centre, radius, depth and one shape parameter. The profile itself is free, so the
/// misfit is a lower bound for any such craterlet at the catalogued centres.
fn craters(lbl: &str, catalogue: &str, l0: &str, counts: &[&str]) -> Res {
    let l0: usize = l0.parse()?;
    let mut counts = counts
        .iter()
        .map(|k| k.parse())
        .collect::<Result<Vec<usize>, _>>()?;
    counts.sort_unstable();
    let catalogue = crater::read(Path::new(catalogue))?;
    let dem = ldem::read(Path::new(lbl))?;
    let lmax = dem.rows / 2 - 1;
    let coeffs = analysis::analyze(&dem, lmax);
    let baseline = harmonic_baseline(&dem, &coeffs, l0, lmax);
    let mut residual = detail(&dem, &coeffs, l0);
    let lattice = splat::Lattice::new(dem.rows, dem.cols);
    println!(
        "\nradial profiles of the largest of {} craters on the L={l0} residual (rms {:.1} m)",
        catalogue.len(),
        lattice.rms(&residual)
    );
    println!(
        "{:>9} {:>9} {:>10} {:>9} {:>8} {:>7} {:>6}",
        "craters", "min D km", "rms (m)", "values", "SH ≈ L", "SH par", "ratio"
    );
    let mut done = 0;
    for count in counts {
        let count = count.min(catalogue.len());
        for c in &catalogue[done..count] {
            crater::remove_profile(&mut residual, &lattice, c, REFERENCE_RADIUS);
        }
        done = count;
        let rms = lattice.rms(&residual);
        let values = real((l0 + 1).pow(2) + 5 * count);
        let (degree, sh_params, ratio) = equivalent(&baseline, rms, values, lmax);
        let smallest = catalogue[..count].last().map_or(0.0, |c| c.diameter / 1e3);
        println!(
            "{count:>9} {smallest:>9.1} {rms:>10.2} {values:>9.0} {degree:>8} {sh_params:>7} {ratio:>6}"
        );
    }

    Ok(())
}

/// Prints one row per count in `kept`: the RMS of `target − approximate(k)` and the value
/// count against the harmonic baseline, with and without the cost of the kept positions
/// among `candidates`. `base` is the value count of the degree-L0 expansion underneath.
#[expect(
    clippy::too_many_arguments,
    reason = "one table, every column has its own input"
)]
fn sparse_table(
    target: &Grid,
    lattice: &splat::Lattice,
    baseline: &[(f64, f64)],
    lmax: usize,
    base: f64,
    candidates: usize,
    kept: &[usize],
    approximate: impl Fn(usize) -> Grid,
) {
    println!(
        "{:>9} {:>10} {:>9} {:>9} {:>8} {:>7} {:>6} {:>8}",
        "kept", "rms (m)", "values", "+index", "SH ≈ L", "SH par", "ratio", "ratio+ix"
    );
    for &k in kept {
        let k = k.min(candidates);
        let mut error = approximate(k);
        for (e, t) in error.data.iter_mut().zip(&target.data) {
            *e = t - *e;
        }
        let rms = lattice.rms(&error);
        let values = base + real(k);
        let indexed = values + mask_entropy(k, candidates) / 32.0;
        let (degree, sh_params, ratio) = equivalent(baseline, rms, values, lmax);
        let (_, _, ratio_indexed) = equivalent(baseline, rms, indexed, lmax);
        println!(
            "{k:>9} {rms:>10.2} {values:>9.0} {indexed:>9.0} {degree:>8} {sh_params:>7} {ratio:>6} {ratio_indexed:>8}"
        );
    }
}

/// Bits to say which `k` of `n` candidates are kept: `n·H(k/n)`.
fn mask_entropy(k: usize, n: usize) -> f64 {
    let p = real(k) / real(n);
    if p <= 0.0 || p >= 1.0 {
        return 0.0;
    }

    -real(n) * (p * p.log2() + (1.0 - p) * (1.0 - p).log2())
}

/// `dem` minus its expansion truncated at degree `l0`: what a detail basis has to fit.
fn detail(dem: &Grid, coeffs: &Coeffs, l0: usize) -> Grid {
    let base = synthesis::grid(&coeffs.truncate(l0), dem.rows, dem.cols);

    Grid {
        rows: dem.rows,
        cols: dem.cols,
        data: dem
            .data
            .iter()
            .zip(&base.data)
            .map(|(d, b)| d - b)
            .collect(),
    }
}

/// Equivalent harmonic degree, its value count and the ratio of that count to `params`,
/// formatted for a table; `>lmax` and dashes when the baseline never gets that low.
fn equivalent(
    baseline: &[(f64, f64)],
    rms: f64,
    params: f64,
    lmax: usize,
) -> (String, String, String) {
    match equivalent_degree(baseline, rms) {
        Some(l) => {
            let p = (l + 1.0).powi(2);
            (
                format!("{l:.0}"),
                format!("{p:.0}"),
                format!("{:.2}", p / params),
            )
        }
        None => (format!(">{lmax}"), "-".into(), "-".into()),
    }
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
