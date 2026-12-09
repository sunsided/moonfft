//! Distance scale bar for the globe, true at the centre of the disc.

use eframe::egui::{Align2, FontId, Painter, Pos2, Stroke, pos2, vec2};

use crate::theme;

/// Longest the bar may be drawn, in points; it is then shortened to a round length.
const MAX_BAR_POINTS: f64 = 160.0;

/// Draws a bar with a round length (1, 2 or 5 × 10ⁿ km) anchored at `origin` (bottom left).
///
/// `points_per_km` is the image scale at the centre of the disc.
pub fn draw(painter: &Painter, origin: Pos2, points_per_km: f64) {
    let km = round_length(MAX_BAR_POINTS / points_per_km);
    #[expect(clippy::cast_possible_truncation, reason = "at most MAX_BAR_POINTS")]
    let width = (km * points_per_km) as f32;
    let stroke = Stroke::new(1.5, theme::ACCENT);
    let (left, right) = (origin, origin + vec2(width, 0.0));

    painter.line_segment([left, right], stroke);
    for (x, tick) in [(left.x, 6.0), (left.x + width / 2.0, 3.0), (right.x, 6.0)] {
        painter.line_segment([pos2(x, origin.y), pos2(x, origin.y - tick)], stroke);
    }

    let label = if km >= 1.0 {
        format!("{km} km")
    } else {
        format!("{} m", km * 1000.0)
    };
    painter.text(
        origin + vec2(0.0, -10.0),
        Align2::LEFT_BOTTOM,
        label,
        FontId::monospace(12.0),
        theme::ACCENT,
    );
}

/// The largest 1, 2 or 5 × 10ⁿ not above `max` (positive).
fn round_length(max: f64) -> f64 {
    let decade = 10f64.powf(max.log10().floor());
    [5.0, 2.0, 1.0]
        .into_iter()
        .map(|m| m * decade)
        .find(|&v| v <= max)
        .unwrap_or(decade)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounds_down_to_one_two_five() {
        assert!((round_length(730.0) - 500.0).abs() < 1e-9);
        assert!((round_length(199.0) - 100.0).abs() < 1e-9);
        assert!((round_length(2.5) - 2.0).abs() < 1e-9);
        assert!((round_length(0.9) - 0.5).abs() < 1e-9);
    }
}
