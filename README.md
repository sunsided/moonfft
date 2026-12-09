# moonfft

[![Pages](https://github.com/sunsided/moonfft/actions/workflows/pages.yml/badge.svg)](https://github.com/sunsided/moonfft/actions/workflows/pages.yml)

**[Try it in the browser →](https://sunsided.github.io/moonfft/)**

The Moon's surface as one 2D function. moonfft derives spherical-harmonic coefficients from
LRO LOLA altimetry and evaluates them anywhere:

![The near side, synthesised from 518 400 coefficients (L = 719)](docs/globe.png)

```text
r(φ, λ) = Σ_{l=0..L} Σ_{m=0..l} [C_lm cos mλ + S_lm sin mλ] · P̄_lm(sin φ)
h(φ, λ) = r(φ, λ) − 1 737 400 m
```

`φ` is latitude and `λ` is east longitude, in the DE421 mean Earth/polar axis frame. The
`P̄_lm` are 4π-normalised, without the Condon-Shortley phase (the pyshtools/SHTOOLS
convention).

## How

The "spherical FFT" is the spherical harmonic transform: an FFT along each latitude ring,
then a Legendre quadrature across rings. The LOLA `LDEM_*` grids are pixel registered, so
their rows sit exactly on the nodes of Fejér's first quadrature rule. Because of this the
forward transform needs no resampling. It is exact for band-limited data up to
`L = rows/2 − 1`, which is 1439 for `ldem_16`.

Truncating the series at a lower degree gives the same Moon with less detail. From left to
right: L = 10 (121 coefficients), L = 45 (2 116) and L = 719 (518 400).

![The near side at L = 10, 45 and 719](docs/degrees.png)

## Use

```sh
scripts/fetch-data.sh                                   # ldem_16 (33 MB) + reference model, into data/
cargo build --release
B=target/release/moonfft
$B analyze  data/ldem_16.lbl 719 data/moon_719.bin      # derive coefficients (1.5 s, 20 threads)
$B eval     data/moon_719.bin -43.31 348.78             # height in m at a point (Tycho)
$B grid     data/moon_719.bin 720 moon.pgm              # render the height map
$B compare  data/moon_719.bin data/Moon_LOLA_shape_719.bshc.gz
$B residual data/moon_719.bin data/ldem_16.lbl 179 359 719
```

`moonfft formula data/moon_719.bin` writes the series out term by term: 518 400 terms at
L = 719, 2 073 600 (155 MB of text) at L = 1439.

## Viewer

```sh
task run            # downloads data and derives L=1439 coefficients on first run
task run L=719      # or any other degree up to 1439
```

The viewer is an egui app (feature `viewer`). The globe is ray-traced in a WGSL shader from a
height/slope texture, which is uploaded once per synthesis, so turning it costs almost no CPU.
The equirectangular map is shaded on the CPU, because it only changes with its settings.
Moving the degree slider (or dragging in the spectrum plot) re-synthesises the surface in
the background. Hovering a point evaluates the series itself there. `task` with no
arguments lists every task.

![Equirectangular map, hypsometric palette, far side in the centre](docs/map.jpg)

The Formula view shows the same series inside the viewer, as one scrolling list that is
generated as you scroll, so every term of even the L = 1439 model can be reached.

![The series written out term by term](docs/formula.png)

*Synthetic detail* adds procedural craters below the resolution of the source data when you
zoom in very far. They are not data, so the toggle is off by default.

## Web

```sh
task wasm:serve     # http://127.0.0.1:8080, live reload
task wasm:build     # static site in dist/
```

The viewer also runs in the browser, through WebGL2. WebGPU is off because Chrome's WebGPU on
Linux/Vulkan can fail at device creation and leave a black page. Trunk builds it
from `index.html`. The L = 719 coefficients (4 MB) are compiled into the wasm, which makes
the site self-contained and about 15 MB in size. Browsers have no threads here, so changing
the degree runs the synthesis on the UI thread, and the page freezes for 1 to 2 s.
`.github/workflows/pages.yml` fetches the data, derives the coefficients and publishes
`dist/` to GitHub Pages on every push to `main`. To turn it on, set Settings → Pages →
Source to "GitHub Actions".

## How correct is it?

### Fit to the source height map

The table gives the area-weighted residual `ldem_16 − model` on the 2880 × 5760 grid of
`ldem_16`.

| L    | resolution (half-wavelength) | coefficients | RMS (m) | max (m) |
|------|------------------------------|--------------|---------|---------|
| 90   | 60 km                        | 8.4 k        | 739.9   | 6596    |
| 179  | 30 km                        | 32 k         | 491.4   | 4731    |
| 359  | 15 km                        | 130 k        | 285.1   | 2935    |
| 719  | 7.6 km                       | 519 k        | 141.6   | 1468    |
| 1439 | 3.8 km                       | 2.07 M       | 49.2    | 1333    |

The published reference models score worse against the same grid: RMS 143.0 m at L=719 and
59.3 m at L=1439. The remaining error is power above degree L (craters smaller than the
resolution), not numerical error. A synthetic round trip at L=64 reproduces the coefficients
to better than 1e-12.

### Agreement with the published coefficients

The reference is Wieczorek, *Spherical harmonic models of the shape of the Moon [LOLA]*,
Zenodo 10.5281/zenodo.10820774 (CC-BY-4.0), derived from `ldem_64_float`. Run with
`moonfft compare`:

| l    | rms ours (m) | rms ref (m) | relative coefficient difference |
|------|--------------|-------------|---------------------------------|
| 0    | 1737151.61   | 1737151.33  | 1.6e-7                          |
| 1    | 1116.95      | 1117.02     | 2.1e-4                          |
| 10   | 184.39       | 184.40      | 8.5e-4                          |
| 100  | 73.32        | 73.41       | 7.8e-3                          |
| 719  | 8.53         | 9.13        | 0.10                            |
| 1439 | 2.48         | 3.19        | 0.31                            |

The table has two separate effects:

- **Amplitude deficit at high degree.** Each `ldem_16` pixel is the average of a 1/16°
  box, and box averaging damps degree l by about sinc²(π·l/5760). That predicts power
  ratios of 0.95 at l=700 and 0.81 at l=1439; we measure 0.93 and 0.78. Deriving from
  `ldem_64` would remove most of it.
- **Small registration offset in the reference.** The relative difference grows linearly
  in l, which points to a rigid shift rather than smoothing. A longitude scan finds the
  minimum about half an `ldem_64` pixel (0.008°, about 240 m) away, and that shift halves
  the difference at l=100. Our grid follows the PDS label formula exactly: sample 1 sits at
  0.03125°E and line 1 at 89.96875°N. Rotating the reference by that half pixel towards
  our model also lowers its misfit to `ldem_16` (143.0 m to 142.5 m). The offset is
  therefore on the reference side, likely from its pixel-to-gridline resampling step. The
  rest of the difference may be a latitude component, which the scan did not test, or
  the different source product: `ldem_64_float` is labelled "preliminary".

## Experiment: Gaussian splats instead of harmonics

Could the same surface be described with fewer numbers as a sum of Gaussian bumps on the
sphere ("splats")? `moonfft splat` (or `task splat`) tests this. It keeps the harmonics up
to L = 90 for the global shape and fits splats to what is left. The splats are placed
greedily, coarse to fine, and then refined jointly with Adam. The comparison is a pure
harmonic expansion of the same grid. Each row below is the number of values needed for
the same area-weighted RMS misfit on `ldem_4` (720 × 1440, 800 Adam steps):

| kernel (values per splat)            | splats | RMS (m) | values | harmonics needed | ratio |
|--------------------------------------|--------|---------|--------|------------------|-------|
| Gaussian (4)                         | 11 392 | 366.5   | 53.8 k | 63.1 k (L=250)   | 1.17  |
| Gaussian (4)                         | 21 872 | 278.5   | 95.8 k | 115.6 k (L=339)  | 1.21  |
| crater: Gaussian minus wider one (5) | 15 227 | 303.2   | 84.4 k | 96.5 k (L=310)   | 1.14  |
| crater: Gaussian minus wider one (5) | 32 287 | 231.3   | 170 k  | ≈170 k (≈L=411)  | ≈1.0  |

Splats save 15–20 % at best, and the crater-shaped kernel does no better than plain
Gaussians. Lunar topography has craters at every scale, with a power-law spectrum, so there
is little empty space for splats to skip, and harmonics are already close to the best
basis. What splats would gain is evaluation speed rather than size. A point depends only on
the few splats near it, while the harmonic series needs all (L + 1)² terms.

To see a fit in the viewer, save it and start the viewer:

```sh
task splat -- gauss 90 800 3 --save=data/splats.bin    # ~1 min on 20 threads
task run
```

The viewer then shows a *Basis* switch. *Harmonics* is the series at the chosen degree.
*Splats* is the saved model. *Difference* is the splats minus the harmonics at the chosen
degree, coloured blue (splats lower) to red (splats higher) over ±600 m. From left to
right below: harmonics at L = 339 (115 600 values), splats (95 769 values) and their
difference. The splats are slightly blobbier, and the difference is noise at the
resolution limit.

![Harmonics at L = 339, the splat model, and their difference](docs/splats.jpg)

The web build has no splat model, because the fit takes too long for CI.

Not tested: degrees above 359 (which needs `ldem_16`), stretched (anisotropic) splats, and
starting from a crater catalogue.

## Limits

- The Legendre recursion runs in f64 with Holmes & Featherstone scaling, which is good to
  about L = 2700. L = 2879 or 5759 needs X-number arithmetic and `ldem_64` (530 MB).
- Evaluating one point costs O(L²): at L=719 that is 260k terms. The whole `eval` command, file loading included, takes 17 ms.

## Data

- LRO LOLA Team, LRO-L-LOLA-4-GDR-V1.0, NASA PDS.
- M. Wieczorek, LOLA shape models, Zenodo, CC-BY-4.0.

## License

The code is licensed under the [EUPL-1.2](LICENSE). The LOLA data and the reference models
keep their own terms (see Data).
