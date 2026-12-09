//! Height field synthesised from the coefficients, plus its slopes, for fast shading.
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
use moonfft::synthesis::{self, Evaluator};
use moonfft::{REFERENCE_RADIUS, real};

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
    /// Degree the terrain was synthesised at.
    pub lmax: usize,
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

impl Terrain {
    /// Synthesises the expansion truncated at `lmax` on a `rows × 2·rows` grid.
    fn synthesize(coeffs: &Coeffs, lmax: usize, rows: usize) -> Self {
        let start = Instant::now();
        let grid = synthesis::grid(&coeffs.truncate(lmax), rows, 2 * rows);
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
            lmax,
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
    /// Request deferred to the next [`Self::poll`] where threads are unavailable: id, degree.
    deferred: Option<(u64, usize)>,
}

impl Worker {
    /// Creates a worker. Grids get enough rows to resolve the full degree, and at least 1024.
    #[must_use]
    pub fn new(coeffs: Coeffs) -> Self {
        let (tx, rx) = channel();
        let rows = (coeffs.lmax + 1).max(1024);

        Self {
            coeffs: Arc::new(coeffs),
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

    /// Starts synthesising at degree `lmax`, superseding any running request.
    pub fn request(&mut self, lmax: usize, ctx: &eframe::egui::Context) {
        self.latest += 1;
        self.busy = true;
        if cfg!(target_arch = "wasm32") {
            self.deferred = Some((self.latest, lmax));
            ctx.request_repaint();
            return;
        }

        let (id, rows, coeffs, tx, ctx) = (
            self.latest,
            self.rows,
            self.coeffs.clone(),
            self.tx.clone(),
            ctx.clone(),
        );
        std::thread::spawn(move || {
            run(id, lmax, rows, &coeffs, &tx);
            ctx.request_repaint();
        });
    }

    /// Returns the result of the latest request once it is ready.
    ///
    /// Runs a deferred request first, blocking this frame.
    pub fn poll(&mut self) -> Option<Job> {
        if let Some((id, lmax)) = self.deferred.take() {
            run(id, lmax, self.rows, &self.coeffs, &self.tx);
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

/// Synthesises request `id` at degree `lmax` and sends the result to `tx`.
fn run(id: u64, lmax: usize, rows: usize, coeffs: &Coeffs, tx: &Sender<(u64, Job)>) {
    let terrain = Terrain::synthesize(coeffs, lmax, rows);
    let evaluator = Evaluator::new(coeffs.truncate(lmax));
    // The UI may have closed; then nobody needs the result.
    let _ = tx.send((id, (terrain, evaluator)));
}
