//! Height field synthesised from the coefficients, plus its slopes, for fast shading.
//!
//! The field is one of three [`Basis`] choices: the truncated harmonic expansion, a fitted
//! [`Alternative`] model (splats, see [`moonfft::splat`], or wavelets, see
//! [`moonfft::wavelet`]), or the difference between the two.
//!
//! Synthesis runs on a background thread ([`Worker`]); the UI keeps showing the previous
//! terrain until the new one arrives. In the browser there are no threads: the request runs
//! inline at the start of the next frame, after the spinner has been drawn once.

use std::f64::consts::{PI, TAU};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Duration;

use web_time::Instant;

use moonfft::coeffs::Coeffs;
use moonfft::grid::Grid;
use moonfft::synthesis::{self, Evaluator};
use moonfft::{REFERENCE_RADIUS, real};
use moonfft::{splat, wavelet};

/// Heights and surface slopes on a pixel-registered grid, ready for bilinear lookups.
pub struct Terrain {
    /// Latitude rows, north to south.
    rows: usize,
    /// Longitude columns, east from 0°.
    cols: usize,
    /// Height above the reference sphere in metres, row-major.
    height: Vec<f32>,
    /// Eastward slope `∂h/∂x` (dimensionless), row-major.
    slope_east: Vec<f32>,
    /// Northward slope `∂h/∂y` (dimensionless), row-major.
    slope_north: Vec<f32>,
    /// Degree the harmonics were truncated at (unused for [`Basis::Model`]).
    pub lmax: usize,
    /// What the heights describe.
    pub basis: Basis,
    /// Wall time the synthesis took.
    pub elapsed: Duration,
}

/// One bilinear lookup of the terrain.
#[derive(Debug, Clone, Copy)]
pub struct Sample {
    /// Height above the reference sphere in metres.
    pub height: f32,
    /// Eastward slope, dimensionless.
    pub east: f32,
    /// Northward slope, dimensionless.
    pub north: f32,
}

/// Which description of the surface the terrain shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Basis {
    /// The spherical-harmonic expansion truncated at the chosen degree.
    Harmonics,
    /// The [`Alternative`] model: low-degree harmonics plus splats or wavelets.
    Model,
    /// Alternative model minus the harmonic expansion at the chosen degree.
    Difference,
}

/// A fitted model in another basis, shown next to the harmonics.
#[derive(Debug, Clone)]
pub enum Alternative {
    /// Low-degree harmonics plus Gaussian splats.
    Splats(splat::model::Model),
    /// Low-degree harmonics plus kept wavelet coefficients.
    Wavelets(wavelet::model::Model),
}

impl Alternative {
    /// Parses a splat or wavelet model file, whichever its magic says.
    ///
    /// # Errors
    ///
    /// Returns `InvalidData` if the bytes are neither model.
    pub fn from_bytes(bytes: &[u8]) -> std::io::Result<Self> {
        if bytes.starts_with(b"MOONWAV") {
            wavelet::model::Model::from_bytes(bytes).map(Self::Wavelets)
        } else {
            splat::model::Model::from_bytes(bytes).map(Self::Splats)
        }
    }

    /// Short name of the basis for buttons and hints.
    #[must_use]
    pub fn name(&self) -> &'static str {
        match self {
            Self::Splats(_) => "Splats",
            Self::Wavelets(_) => "Wavelets",
        }
    }

    /// What the model holds, with counts formatted by `group`.
    #[must_use]
    pub fn summary(&self, group: impl Fn(usize) -> String) -> String {
        match self {
            Self::Splats(m) => format!("{} splats", group(m.splats.len())),
            Self::Wavelets(m) => format!(
                "{} {:?} coefficients, {} levels",
                group(m.kept.len()),
                m.wavelet,
                m.levels
            ),
        }
    }

    /// Degree of the harmonic base underneath.
    #[must_use]
    pub fn base_degree(&self) -> usize {
        match self {
            Self::Splats(m) => m.base.lmax,
            Self::Wavelets(m) => m.base.lmax,
        }
    }

    /// Numbers the model costs.
    #[must_use]
    pub fn params(&self) -> usize {
        match self {
            Self::Splats(m) => m.params(),
            Self::Wavelets(m) => m.params(),
        }
    }

    /// Radius on a pixel-registered `rows × cols` grid, metres.
    #[must_use]
    pub fn grid(&self, rows: usize, cols: usize) -> Grid {
        match self {
            Self::Splats(m) => m.grid(rows, cols),
            Self::Wavelets(m) => m.grid(rows, cols),
        }
    }

    /// Height in metres above the reference sphere at `lat`/east `lon` in degrees.
    #[must_use]
    pub fn height(&self, lat: f64, lon: f64) -> f64 {
        match self {
            Self::Splats(m) => m.height(lat, lon),
            Self::Wavelets(m) => m.height(lat, lon),
        }
    }
}

/// One synthesis request: truncation degree and basis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Request {
    /// Harmonic truncation degree.
    pub lmax: usize,
    /// What to synthesise.
    pub basis: Basis,
}

impl Terrain {
    /// Synthesises `request` on a `rows × 2·rows` grid.
    ///
    /// # Panics
    ///
    /// Panics if `request` needs an alternative model and `alternative` is `None`.
    fn synthesize(
        coeffs: &Coeffs,
        alternative: Option<&Alternative>,
        request: Request,
        rows: usize,
    ) -> Self {
        let start = Instant::now();
        let cols = 2 * rows;
        let harmonics = || synthesis::grid(&coeffs.truncate(request.lmax), rows, cols);
        let model = || {
            alternative
                .expect("alternative bases are only offered with a model")
                .grid(rows, cols)
        };
        let grid = match request.basis {
            Basis::Harmonics => harmonics(),
            Basis::Model => model(),
            Basis::Difference => difference(&model(), &harmonics()),
        };
        #[expect(
            clippy::cast_possible_truncation,
            reason = "heights fit f32 at mm precision"
        )]
        let height: Vec<f32> = grid
            .data
            .iter()
            .map(|r| (r - REFERENCE_RADIUS) as f32)
            .collect();
        let (slope_east, slope_north) = slopes(&height, rows, grid.cols);

        Self {
            rows,
            cols: grid.cols,
            height,
            slope_east,
            slope_north,
            lmax: request.lmax,
            basis: request.basis,
            elapsed: start.elapsed(),
        }
    }

    /// Number of latitude rows of the synthesised grid.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Height, eastward slope and northward slope arrays, row-major, north to south.
    #[must_use]
    pub fn fields(&self) -> (&[f32], &[f32], &[f32]) {
        (&self.height, &self.slope_east, &self.slope_north)
    }

    /// Number of longitude columns of the synthesised grid.
    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Bilinear sample at latitude/longitude in radians.
    #[must_use]
    pub fn sample(&self, lat: f64, lon: f64) -> Sample {
        let fr = ((PI / 2.0 - lat) / PI * real(self.rows) - 0.5).clamp(0.0, real(self.rows - 1));
        let fc = (lon.rem_euclid(TAU) / TAU * real(self.cols) - 0.5).rem_euclid(real(self.cols));
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped non-negative, in range"
        )]
        let (r0, c0) = (fr as usize, fc as usize);
        let r1 = (r0 + 1).min(self.rows - 1);
        let c1 = (c0 + 1) % self.cols;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "fractional weights in [0, 1)"
        )]
        let (tr, tc) = ((fr - real(r0)) as f32, (fc - real(c0)) as f32);
        let corners = [(r0, c0), (r0, c1), (r1, c0), (r1, c1)].map(|(r, c)| r * self.cols + c);
        let weights = [
            (1.0 - tr) * (1.0 - tc),
            (1.0 - tr) * tc,
            tr * (1.0 - tc),
            tr * tc,
        ];
        let mix = |v: &[f32]| corners.iter().zip(weights).map(|(&i, w)| v[i] * w).sum();

        Sample {
            height: mix(&self.height),
            east: mix(&self.slope_east),
            north: mix(&self.slope_north),
        }
    }
}

/// `a − b` as a radius grid, offset by the reference radius so it reads as a height.
fn difference(a: &Grid, b: &Grid) -> Grid {
    Grid {
        rows: a.rows,
        cols: a.cols,
        data: a
            .data
            .iter()
            .zip(&b.data)
            .map(|(x, y)| x - y + REFERENCE_RADIUS)
            .collect(),
    }
}

/// Central-difference slopes `(east, north)` of a height grid on the lunar sphere.
fn slopes(height: &[f32], rows: usize, cols: usize) -> (Vec<f32>, Vec<f32>) {
    let mut east = vec![0.0; height.len()];
    let mut north = vec![0.0; height.len()];
    let d_theta = PI / real(rows);
    let d_lambda = TAU / real(cols);

    for j in 0..rows {
        let colat = (real(j) + 0.5) * d_theta;
        let (up, down) = (j.saturating_sub(1), (j + 1).min(rows - 1));
        #[expect(clippy::cast_possible_truncation, reason = "metre spacings fit f32")]
        let (dx, dy) = (
            (2.0 * d_lambda * REFERENCE_RADIUS * colat.sin()) as f32,
            (real(down - up) * d_theta * REFERENCE_RADIUS) as f32,
        );
        for k in 0..cols {
            let (left, right) = ((k + cols - 1) % cols, (k + 1) % cols);
            let i = j * cols + k;
            east[i] = (height[j * cols + right] - height[j * cols + left]) / dx;
            north[i] = (height[up * cols + k] - height[down * cols + k]) / dy;
        }
    }

    (east, north)
}

/// What the worker sends back: the terrain and an exact point evaluator at the same degree.
pub type Job = (Terrain, Evaluator);

/// Background synthesis; only the most recent request's result is kept.
pub struct Worker {
    /// Full-degree coefficients, shared read-only with worker threads.
    coeffs: Arc<Coeffs>,
    /// Fitted alternative model, if one was loaded.
    alternative: Option<Arc<Alternative>>,
    /// Grid rows used for every synthesis.
    rows: usize,
    /// Results tagged with their request number.
    rx: Receiver<(u64, Job)>,
    /// Sender cloned into each worker thread.
    tx: Sender<(u64, Job)>,
    /// Number of the latest request; older results are dropped.
    latest: u64,
    /// Whether a request is still running.
    pub busy: bool,
    /// Request deferred to the next [`Self::poll`] where threads are unavailable.
    deferred: Option<(u64, Request)>,
}

impl Worker {
    /// Creates a worker. Grids get enough rows to resolve the full degree, and at least 1024.
    #[must_use]
    pub fn new(coeffs: Coeffs, alternative: Option<Alternative>) -> Self {
        let (tx, rx) = channel();
        let rows = (coeffs.lmax + 1).max(1024);

        Self {
            coeffs: Arc::new(coeffs),
            alternative: alternative.map(Arc::new),
            rows,
            rx,
            tx,
            latest: 0,
            busy: false,
            deferred: None,
        }
    }

    /// Full-degree coefficients.
    #[must_use]
    pub fn coeffs(&self) -> &Coeffs {
        &self.coeffs
    }

    /// The alternative model, if one was loaded.
    #[must_use]
    pub fn alternative(&self) -> Option<&Alternative> {
        self.alternative.as_deref()
    }

    /// Starts synthesising `request`, superseding any running request.
    pub fn request(&mut self, request: Request, ctx: &eframe::egui::Context) {
        self.latest += 1;
        self.busy = true;
        if cfg!(target_arch = "wasm32") {
            self.deferred = Some((self.latest, request));
            ctx.request_repaint();
            return;
        }

        let (id, rows, coeffs, alternative, tx, ctx) = (
            self.latest,
            self.rows,
            self.coeffs.clone(),
            self.alternative.clone(),
            self.tx.clone(),
            ctx.clone(),
        );
        std::thread::spawn(move || {
            run(id, request, rows, (&coeffs, alternative.as_deref()), &tx);
            ctx.request_repaint();
        });
    }

    /// Returns the result of the latest request once it is ready.
    ///
    /// Runs a deferred request first, blocking this frame.
    pub fn poll(&mut self) -> Option<Job> {
        if let Some((id, request)) = self.deferred.take() {
            let sources = (self.coeffs.as_ref(), self.alternative.as_deref());
            run(id, request, self.rows, sources, &self.tx);
        }

        let mut newest = None;
        while let Ok((id, job)) = self.rx.try_recv() {
            if id == self.latest {
                self.busy = false;
                newest = Some(job);
            }
        }

        newest
    }
}

/// Synthesises `request` (number `id`) and sends the result to `tx`.
fn run(
    id: u64,
    request: Request,
    rows: usize,
    (coeffs, alternative): (&Coeffs, Option<&Alternative>),
    tx: &Sender<(u64, Job)>,
) {
    let terrain = Terrain::synthesize(coeffs, alternative, request, rows);
    let evaluator = Evaluator::new(coeffs.truncate(request.lmax));
    // The UI may have closed; then nobody needs the result.
    let _ = tx.send((id, (terrain, evaluator)));
}
