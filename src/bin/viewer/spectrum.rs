//! Interactive log-log plot of the topography's RMS amplitude per spherical-harmonic degree.
//!
//! Degrees up to the current truncation are drawn in the accent colour, the discarded tail in
//! grey. Clicking or dragging on the plot picks a new truncation degree.

use eframe::egui::{
    self, Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke, Ui, pos2, vec2,
};
use moonfft::real;

use crate::theme;

/// Lowest and highest log10 RMS amplitude on the vertical axis, metres.
const Y_RANGE: (f64, f64) = (0.0, 3.2);

/// Draws the spectrum of `rms` (index = degree) and returns a degree the user picked.
pub fn show(ui: &mut Ui, rms: &[f64], degree: usize) -> Option<usize> {
    let lmax = rms.len() - 1;
    let (rect, response) =
        ui.allocate_exact_size(vec2(ui.available_width(), 130.0), Sense::click_and_drag());
    let plot = Rect::from_min_max(rect.min + vec2(30.0, 6.0), rect.max - vec2(4.0, 18.0));
    let to_screen = |l: f64, value: f64| {
        let x = l.max(1.0).log10() / real(lmax).log10();
        let y = (value.max(1.0).log10() - Y_RANGE.0) / (Y_RANGE.1 - Y_RANGE.0);
        #[expect(clippy::cast_possible_truncation, reason = "screen coordinates")]
        pos2(
            plot.left() + (x as f32) * plot.width(),
            plot.bottom() - (y as f32) * plot.height(),
        )
    };

    let painter = ui.painter_at(rect);
    painter.rect_filled(plot, 4.0, theme::INSET);
    draw_axes(&painter, plot, &to_screen, lmax);

    let (kept, dropped) = split_curve(rms, degree, &to_screen);
    painter.add(Shape::line(dropped, Stroke::new(1.5, theme::MUTED)));
    painter.add(Shape::line(kept, Stroke::new(2.0, theme::ACCENT)));

    let marker = to_screen(real(degree), rms[degree]);
    painter.line_segment(
        [pos2(marker.x, plot.top()), pos2(marker.x, plot.bottom())],
        Stroke::new(1.0, theme::ACCENT_DIM),
    );
    painter.circle_filled(marker, 3.5, theme::ACCENT);

    let click = response.interact_pointer_pos()?;
    let frac = f64::from(((click.x - plot.left()) / plot.width()).clamp(0.0, 1.0));
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "rounded degree in 1..=lmax"
    )]
    Some((real(lmax).powf(frac).round() as usize).clamp(1, lmax))
}

/// Draws gridlines and labels for decades of degree and amplitude.
fn draw_axes(
    painter: &egui::Painter,
    plot: Rect,
    to_screen: &impl Fn(f64, f64) -> Pos2,
    lmax: usize,
) {
    let grid = Stroke::new(1.0, theme::GRID);
    let font = FontId::proportional(10.0);
    for decade in [1.0, 10.0, 100.0, 1000.0]
        .into_iter()
        .filter(|&l| l <= real(lmax))
    {
        let x = to_screen(decade, 1.0).x;
        painter.line_segment([pos2(x, plot.top()), pos2(x, plot.bottom())], grid);
        painter.text(
            pos2(x, plot.bottom() + 2.0),
            Align2::CENTER_TOP,
            format!("{decade}"),
            font.clone(),
            theme::MUTED,
        );
    }

    for (value, label) in [(1.0, "1 m"), (10.0, "10"), (100.0, "100"), (1000.0, "1 km")] {
        let y = to_screen(1.0, value).y;
        painter.line_segment([pos2(plot.left(), y), pos2(plot.right(), y)], grid);
        painter.text(
            pos2(plot.left() - 3.0, y),
            Align2::RIGHT_CENTER,
            label,
            font.clone(),
            theme::MUTED,
        );
    }

    painter.text(
        plot.left_bottom() + vec2(6.0, -4.0),
        Align2::LEFT_BOTTOM,
        "RMS per degree",
        font,
        Color32::from_gray(150),
    );
}

/// Screen points of the curve, split into the kept degrees and the dropped tail (joined).
fn split_curve(
    rms: &[f64],
    degree: usize,
    to_screen: &impl Fn(f64, f64) -> Pos2,
) -> (Vec<Pos2>, Vec<Pos2>) {
    let (mut kept, mut dropped) = (Vec::new(), Vec::new());
    for l in log_spaced(rms.len() - 1) {
        let p = to_screen(real(l), rms[l]);
        if l <= degree {
            kept.push(p);
        } else {
            if dropped.is_empty() {
                dropped.extend(kept.last());
            }

            dropped.push(p);
        }
    }

    (kept, dropped)
}

/// About 300 degrees from 1 to `lmax`, evenly spaced on a log axis, always ending at `lmax`.
fn log_spaced(lmax: usize) -> impl Iterator<Item = usize> {
    let steps = 300;
    let mut last = 0;
    (0..=steps).filter_map(move |i| {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "degree in 1..=lmax"
        )]
        let l = real(lmax).powf(real(i) / real(steps)).round() as usize;
        (l > last).then(|| {
            last = l;
            l
        })
    })
}
