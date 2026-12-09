//! Interactive viewer for the lunar spherical-harmonic model.
//!
//! Shows the Moon as a ray-traced globe or a shaded map, synthesised from the coefficients
//! truncated at a chosen degree. Hovering reads out the height by evaluating the series
//! itself at that point.
//!
//! ```mermaid
//! flowchart LR
//!     C[coefficients: file or embedded on web] --> W[terrain::Worker thread]
//!     W -->|Terrain + Evaluator| A[App]
//!     A --> G[gpu: globe shader]
//!     A --> R[render: CPU map]
//!     R --> T[egui texture]
//!     A --> S[spectrum plot]
//!     S -->|picked degree| W
//! ```

mod formula_view;
mod gpu;
#[cfg(not(target_arch = "wasm32"))]
mod native;
mod render;
mod scale;
mod spectrum;
mod spin;
mod terrain;
mod theme;
#[cfg(target_arch = "wasm32")]
mod web;

use std::time::Duration;

use web_time::Instant;

use eframe::egui::{self, Color32, RichText, Sense, TextureHandle, TextureOptions, Ui, pos2, vec2};
use moonfft::coeffs::Coeffs;
use moonfft::synthesis::Evaluator;
use moonfft::{REFERENCE_RADIUS, real};

use crate::render::{Look, Palette, View};
use crate::spin::Spin;
use crate::terrain::{Alternative, Basis, Request, Terrain, Worker};

/// Allowed globe zoom: disc radius as a fraction of half the shorter view side.
const ZOOM_RANGE: std::ops::RangeInclusive<f64> = 0.4..=40.0;

/// While the surface moves under a still cursor, re-evaluate the readout at most this often.
const PROBE_INTERVAL: Duration = Duration::from_millis(200);

#[cfg(not(target_arch = "wasm32"))]
fn main() -> eframe::Result {
    native::run()
}

#[cfg(target_arch = "wasm32")]
fn main() {
    web::start();
}

/// Creates the app inside eframe: theme, GPU pipeline, first synthesis.
///
/// # Errors
///
/// Fails when eframe runs without the wgpu renderer.
fn create_app(
    cc: &eframe::CreationContext<'_>,
    coeffs: Coeffs,
    alternative: Option<Alternative>,
) -> Result<Box<dyn eframe::App>, Box<dyn std::error::Error + Send + Sync>> {
    theme::apply(&cc.egui_ctx);
    let state = cc
        .wgpu_render_state
        .as_ref()
        .ok_or("the viewer needs the wgpu renderer")?;
    gpu::install(state);

    Ok(Box::new(App::new(coeffs, alternative, &cc.egui_ctx)))
}

/// Which projection the central view shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// Orthographic ray-traced sphere.
    Globe,
    /// Equirectangular map of the whole surface.
    Map,
    /// The series written out term by term.
    Formula,
}

/// A texture plus the inputs it was rendered from, to skip redundant re-renders.
struct Cached<K> {
    /// Uploaded image.
    texture: TextureHandle,
    /// Render inputs; a mismatch means the texture is stale.
    key: K,
}

/// Inputs that determine the map image: degree, basis, look.
type MapKey = (usize, Basis, Look);

/// A point under the cursor with its exact height.
struct Probe {
    /// Latitude in degrees.
    lat: f64,
    /// East longitude in degrees, 0..360.
    lon: f64,
    /// Height from evaluating the series at the point, metres.
    height: f64,
    /// Time the evaluation took, microseconds.
    micros: u128,
    /// When the evaluation ran.
    at: Instant,
}

/// Application state.
struct App {
    /// Background synthesis.
    worker: Worker,
    /// Latest synthesised terrain; `None` until the first one arrives.
    terrain: Option<Terrain>,
    /// Exact evaluator at the terrain's degree.
    evaluator: Option<Evaluator>,
    /// RMS amplitude per degree of the full model, metres.
    rms: Vec<f64>,
    /// Truncation degree selected in the UI.
    degree: usize,
    /// What the surface shows: harmonics, the alternative model, or their difference.
    basis: Basis,
    /// Request last sent to the worker.
    requested: Request,
    /// Colouring and lighting.
    look: Look,
    /// Globe camera.
    view: View,
    /// Globe or map.
    mode: Mode,
    /// Drag momentum and auto-spin.
    spin: Spin,
    /// Whether the globe adds synthetic craters below the model's resolution.
    detail: bool,
    /// Scroll state of the formula view.
    formula: formula_view::Scroll,
    /// Rendered map.
    map: Option<Cached<MapKey>>,
    /// Point under the cursor, if any.
    probe: Option<Probe>,
}

impl App {
    /// Creates the app and starts synthesising the default view.
    fn new(coeffs: Coeffs, alternative: Option<Alternative>, ctx: &egui::Context) -> Self {
        let rms = coeffs.degree_power().iter().map(|p| p.sqrt()).collect();
        let degree = coeffs.lmax.min(719);
        let mut worker = Worker::new(coeffs, alternative);
        let requested = Request {
            lmax: degree,
            basis: Basis::Harmonics,
        };
        worker.request(requested, ctx);

        Self {
            worker,
            terrain: None,
            evaluator: None,
            rms,
            degree,
            basis: Basis::Harmonics,
            requested,
            look: Look {
                palette: Palette::Regolith,
                exaggeration: 3.0,
                sun_azimuth: -62.0,
                sun_elevation: 18.0,
            },
            view: View {
                yaw: 0.0,
                pitch: 0.0,
                zoom: 0.92,
            },
            mode: Mode::Globe,
            spin: Spin::default(),
            detail: false,
            formula: formula_view::Scroll::default(),
            map: None,
            probe: None,
        }
    }

    /// Takes a finished synthesis (uploading it to the GPU) and requests a new one once the
    /// degree has settled.
    fn sync_worker(&mut self, ui: &Ui, frame: &eframe::Frame) {
        if let Some((terrain, evaluator)) = self.worker.poll() {
            if let Some(state) = frame.wgpu_render_state() {
                gpu::upload(state, &terrain);
            }

            self.terrain = Some(terrain);
            self.evaluator = Some(evaluator);
            self.probe = None;
        }

        let wanted = Request {
            lmax: self.degree,
            basis: self.basis,
        };
        let settled = !ui.input(|i| i.pointer.any_down());
        if settled && wanted != self.requested {
            self.requested = wanted;
            self.worker.request(wanted, ui.ctx());
        }
    }

    /// The look with the palette the current basis needs: differences use the diverging one.
    fn effective_look(&self) -> Look {
        match self.basis {
            Basis::Difference => Look {
                palette: Palette::Difference,
                ..self.look
            },
            Basis::Harmonics | Basis::Model => self.look,
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut Ui, frame: &mut eframe::Frame) {
        self.sync_worker(ui, frame);
        egui::Panel::left("controls")
            .resizable(false)
            .exact_size(320.0)
            .frame(egui::Frame::new().fill(theme::PANEL).inner_margin(18))
            .show(ui, |ui| self.controls(ui));
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(theme::SPACE))
            .show(ui, |ui| match self.mode {
                Mode::Globe => self.globe_view(ui),
                Mode::Map => self.map_view(ui),
                Mode::Formula => self.formula_view(ui),
            });
    }
}

impl App {
    /// The side panel: title, degree, look, view and readout sections.
    fn controls(&mut self, ui: &mut Ui) {
        ui.label(
            RichText::new("moonfft")
                .size(26.0)
                .strong()
                .color(Color32::from_gray(235)),
        );
        ui.label(RichText::new("The Moon as one 2D function").color(theme::MUTED));
        ui.add_space(14.0);

        self.degree_section(ui);
        if self.worker.alternative().is_some() {
            section(ui, "Basis");
            self.basis_section(ui);
        }

        section(ui, "Surface");
        self.look_section(ui);
        section(ui, "View");
        self.view_section(ui);
        section(ui, "Under the cursor");
        self.probe_section(ui);
    }

    /// Degree slider, presets, spectrum and model statistics.
    fn degree_section(&mut self, ui: &mut Ui) {
        section(ui, "Truncation degree");
        let lmax = self.worker.coeffs().lmax;
        ui.add(
            egui::Slider::new(&mut self.degree, 1..=lmax)
                .logarithmic(true)
                .text("L"),
        );
        ui.horizontal(|ui| {
            for preset in [10, 45, 180, 719, 1439].into_iter().filter(|&p| p <= lmax) {
                ui.selectable_value(&mut self.degree, preset, preset.to_string());
            }
        });

        if let Some(picked) = spectrum::show(ui, &self.rms, self.degree) {
            self.degree = picked;
        }

        let l = real(self.degree);
        stat(
            ui,
            "coefficients",
            &group_thousands((self.degree + 1) * (self.degree + 1)),
        );
        stat(
            ui,
            "resolution",
            &format!(
                "{:.1} km",
                std::f64::consts::PI * REFERENCE_RADIUS / l / 1000.0
            ),
        );
        match (&self.terrain, self.worker.busy) {
            (_, true) => {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(
                        RichText::new(format!("synthesising L = {}", self.requested.lmax))
                            .color(theme::MUTED),
                    );
                });
            }
            (Some(t), false) => stat(
                ui,
                "synthesis",
                &format!("{:.0} ms", t.elapsed.as_secs_f64() * 1000.0),
            ),
            (None, false) => {}
        }
    }

    /// Switch between harmonics, the alternative model and their difference, with model
    /// stats.
    fn basis_section(&mut self, ui: &mut Ui) {
        let Some(model) = self.worker.alternative() else {
            return;
        };

        let name = model.name();
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.basis, Basis::Harmonics, "Harmonics");
            ui.selectable_value(&mut self.basis, Basis::Model, name);
            ui.selectable_value(&mut self.basis, Basis::Difference, "Difference");
        });
        stat(
            ui,
            "model",
            &format!(
                "{} on L={}",
                model.summary(group_thousands),
                model.base_degree()
            ),
        );
        stat(ui, "values", &group_thousands(model.params()));
        let name = name.to_lowercase();
        let hint = match self.basis {
            Basis::Harmonics => "the series truncated at L".to_owned(),
            Basis::Model => format!(
                "L={} harmonics plus {name}; L is ignored",
                model.base_degree()
            ),
            Basis::Difference => format!("{name} minus harmonics at L; blue lower, red higher"),
        };
        ui.label(RichText::new(hint).small().color(theme::MUTED));
    }

    /// Palette, exaggeration and sun controls.
    fn look_section(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.look.palette, Palette::Regolith, "Regolith");
            ui.selectable_value(&mut self.look.palette, Palette::Hypsometric, "Hypsometric");
        });
        ui.toggle_value(&mut self.detail, "Synthetic detail")
            .on_hover_text("Craters below the resolution of the source data, shown only when zoomed in that far. Not data.");
        ui.add(
            egui::Slider::new(&mut self.look.exaggeration, 0.5..=20.0)
                .logarithmic(true)
                .text("relief ×"),
        );
        ui.add(
            egui::Slider::new(&mut self.look.sun_azimuth, -180.0..=180.0)
                .suffix("°")
                .text("sun azimuth"),
        );
        ui.add(
            egui::Slider::new(&mut self.look.sun_elevation, 2.0..=90.0)
                .suffix("°")
                .text("sun elevation"),
        );
    }

    /// Projection switch and globe camera controls.
    fn view_section(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.mode, Mode::Globe, "Globe");
            ui.selectable_value(&mut self.mode, Mode::Map, "Map");
            ui.selectable_value(&mut self.mode, Mode::Formula, "Formula");
        });
        if self.mode == Mode::Formula {
            ui.toggle_value(&mut self.formula.auto, "Auto-scroll");
        }

        if self.mode == Mode::Globe {
            ui.horizontal(|ui| {
                ui.toggle_value(&mut self.spin.enabled, "Spin");
                for (name, yaw) in [("Near side", 0.0), ("Far side", 180.0)] {
                    if ui.button(name).clicked() {
                        self.view = View {
                            yaw: f64::to_radians(yaw),
                            pitch: 0.0,
                            ..self.view
                        };
                    }
                }

                if ui.button("South pole").clicked() {
                    self.view = View {
                        pitch: f64::to_radians(80.0),
                        ..self.view
                    };
                }
            });
            ui.add(
                egui::Slider::new(&mut self.view.zoom, ZOOM_RANGE)
                    .logarithmic(true)
                    .max_decimals(1)
                    .suffix("×")
                    .text("zoom"),
            );
            ui.label(
                RichText::new("drag or flick to turn · scroll to zoom")
                    .small()
                    .color(theme::MUTED),
            );
        }
    }

    /// Latitude, longitude and exact height of the point under the cursor.
    fn probe_section(&self, ui: &mut Ui) {
        let Some(p) = &self.probe else {
            ui.label(RichText::new("hover the Moon").color(theme::MUTED));
            return;
        };

        let (ns, ew) = (
            if p.lat >= 0.0 { 'N' } else { 'S' },
            if p.lon <= 180.0 { 'E' } else { 'W' },
        );
        let lon = if p.lon <= 180.0 { p.lon } else { 360.0 - p.lon };
        stat(
            ui,
            "position",
            &format!("{:.2}°{ns}  {lon:.2}°{ew}", p.lat.abs()),
        );
        ui.label(
            RichText::new(format!("{:+.1} m", p.height))
                .size(24.0)
                .color(theme::ACCENT)
                .monospace(),
        );
        stat(ui, "evaluated in", &format!("{} µs", p.micros));
    }

    /// Updates [`Self::probe`] for the point at `lat`/`lon` in radians.
    ///
    /// Evaluating costs milliseconds at high degree, so while only the surface moves (spin)
    /// and the pointer is still, it runs at most every [`PROBE_INTERVAL`].
    fn probe_at(&mut self, lat: f64, lon: f64, pointer_moved: bool) {
        let Some(evaluator) = &mut self.evaluator else {
            return;
        };
        let model = self.worker.alternative();
        let basis = self.terrain.as_ref().map_or(Basis::Harmonics, |t| t.basis);
        let (lat, lon) = (lat.to_degrees(), lon.to_degrees().rem_euclid(360.0));
        let due = self.probe.as_ref().is_none_or(|p| {
            let moved = (p.lat - lat).abs() + (p.lon - lon).abs() > 1e-3;
            moved && (pointer_moved || p.at.elapsed() >= PROBE_INTERVAL)
        });
        if due {
            let start = Instant::now();
            let height = match (basis, model) {
                (Basis::Model, Some(m)) => m.height(lat, lon),
                (Basis::Difference, Some(m)) => m.height(lat, lon) - evaluator.height(lat, lon),
                _ => evaluator.height(lat, lon),
            };
            self.probe = Some(Probe {
                lat,
                lon,
                height,
                micros: start.elapsed().as_micros(),
                at: start,
            });
        }
    }

    /// The globe: queue the GPU draw, and handle turning, zooming and hovering.
    fn globe_view(&mut self, ui: &mut Ui) {
        let rect = ui.max_rect();
        let side_points = rect.width().min(rect.height());
        let response = ui.allocate_rect(rect, Sense::click_and_drag());
        self.turn_globe(ui, &response, side_points);

        if self.terrain.is_none() {
            return loading(ui, rect);
        }

        let frame = gpu::Frame {
            rect,
            pixels_per_point: ui.ctx().pixels_per_point(),
            lmax: self.worker.coeffs().lmax,
            detail: self.detail,
        };
        ui.painter()
            .add(gpu::callback(frame, &self.effective_look(), &self.view));
        let points_per_km =
            f64::from(side_points / 2.0) * self.view.zoom / (REFERENCE_RADIUS / 1000.0);
        scale::draw(
            ui.painter(),
            rect.left_bottom() + vec2(28.0, -28.0),
            points_per_km,
        );

        if let Some(pos) = response.hover_pos() {
            let u = f64::from((pos.x - rect.center().x) / (side_points / 2.0));
            let v = f64::from((rect.center().y - pos.y) / (side_points / 2.0));
            match self.view.pick(u, v) {
                Some((lat, lon)) => self.probe_at(lat, lon, ui.input(|i| i.pointer.is_moving())),
                None => self.probe = None,
            }
        }
    }

    /// Applies drag (with flick momentum), scroll, double-click and auto-spin to the camera.
    fn turn_globe(&mut self, ui: &Ui, response: &egui::Response, side_points: f32) {
        let radius = f64::from(side_points / 2.0) * self.view.zoom;
        let dt = f64::from(ui.input(|i| i.stable_dt));
        if response.dragged() {
            let delta = response.drag_delta();
            let (d_yaw, d_pitch) = (-f64::from(delta.x) / radius, -f64::from(delta.y) / radius);
            self.spin.drag(&mut self.view, d_yaw, d_pitch, dt);
        }

        if response.drag_stopped() {
            self.spin.release();
        }

        if response.hovered() {
            let scroll = f64::from(ui.input(|i| i.smooth_scroll_delta.y));
            self.view.zoom = (self.view.zoom * (scroll * 0.002).exp())
                .clamp(*ZOOM_RANGE.start(), *ZOOM_RANGE.end());
        }

        if response.double_clicked() {
            self.view = View {
                yaw: 0.0,
                pitch: 0.0,
                zoom: 0.92,
            };
        }

        if self.spin.advance(&mut self.view, dt) {
            ui.ctx().request_repaint();
        }
    }

    /// The series of the current truncation, written out and scrolling.
    fn formula_view(&mut self, ui: &mut Ui) {
        match &self.evaluator {
            Some(evaluator) => formula_view::show(ui, evaluator.coeffs(), &mut self.formula),
            None => loading(ui, ui.max_rect()),
        }
    }

    /// The map: render if stale, fit 2:1 into the panel, and handle hovering.
    fn map_view(&mut self, ui: &mut Ui) {
        let rect = ui.max_rect();
        let Some(terrain) = &self.terrain else {
            return loading(ui, rect);
        };
        let width = rect.width().min(rect.height() * 2.0) - 24.0;
        let frame = egui::Rect::from_center_size(rect.center(), vec2(width, width / 2.0));
        let response = ui.allocate_rect(frame, Sense::hover());

        let look = self.effective_look();
        let key = (terrain.lmax, terrain.basis, look);
        let cols = terrain.cols();
        let map = refresh(&mut self.map, ui.ctx(), "map", key, || {
            render::map(terrain, &look, cols)
        });
        ui.painter().image(
            map.id(),
            frame,
            egui::Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
            Color32::WHITE,
        );

        if let Some(pos) = response.hover_pos() {
            let lon = f64::from((pos.x - frame.left()) / frame.width()) * std::f64::consts::TAU;
            let lat =
                (0.5 - f64::from((pos.y - frame.top()) / frame.height())) * std::f64::consts::PI;
            self.probe_at(lat, lon, true);
        }
    }
}

/// Returns the cached texture, re-rendering it first when `key` differs from its inputs.
fn refresh<'a, K: PartialEq>(
    cache: &'a mut Option<Cached<K>>,
    ctx: &egui::Context,
    name: &str,
    key: K,
    render: impl FnOnce() -> egui::ColorImage,
) -> &'a TextureHandle {
    match cache {
        Some(c) if c.key == key => {}
        Some(c) => {
            c.texture.set(render(), TextureOptions::LINEAR);
            c.key = key;
        }
        None => {
            let texture = ctx.load_texture(name, render(), TextureOptions::LINEAR);
            *cache = Some(Cached { texture, key });
        }
    }

    &cache.as_ref().expect("filled above").texture
}

/// Spinner shown in the middle of `rect` until the first terrain arrives.
fn loading(ui: &mut Ui, rect: egui::Rect) {
    ui.put(
        egui::Rect::from_center_size(rect.center(), vec2(40.0, 40.0)),
        egui::Spinner::new().size(32.0),
    );
}

/// A section heading with some space above it.
fn section(ui: &mut Ui, title: &str) {
    ui.add_space(12.0);
    ui.label(
        RichText::new(title.to_uppercase())
            .small()
            .strong()
            .color(theme::ACCENT),
    );
    ui.add_space(2.0);
}

/// One `name   value` line, name muted and value right-aligned.
fn stat(ui: &mut Ui, name: &str, value: &str) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(name).color(theme::MUTED));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(RichText::new(value).monospace());
        });
    });
}

/// Formats `n` with thin-space thousands separators.
fn group_thousands(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push('\u{2009}');
        }

        out.push(c);
    }

    out
}
