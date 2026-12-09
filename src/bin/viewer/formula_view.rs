//! The series written out, every term, in one endlessly scrolling list.
//!
//! Only the visible rows are formatted each frame ([`moonfft::formula::term`] is O(1) per
//! term), so all `(L + 1)²` terms stay scrollable even at two million. With auto-scroll on,
//! the list rolls by like credits and starts over at the end; scrolling by hand stops it.

use eframe::egui::{self, RichText, ScrollArea, TextStyle, Ui};
use moonfft::coeffs::Coeffs;
use moonfft::formula;

use crate::theme;

/// Auto-scroll speed in points per second.
const ROLL_SPEED: f32 = 90.0;

/// Scroll state of the formula list.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scroll {
    /// Whether the list rolls by itself.
    pub auto: bool,
    /// Current vertical offset in points.
    offset: f32,
}

impl Default for Scroll {
    fn default() -> Self {
        Self {
            auto: true,
            offset: 0.0,
        }
    }
}

/// Shows the definition, then every term of `coeffs` (the current truncation).
pub fn show(ui: &mut Ui, coeffs: &Coeffs, scroll: &mut Scroll) {
    let count = formula::term_count(coeffs.lmax);
    egui::Frame::new().inner_margin(28).show(ui, |ui| {
        header(ui, coeffs.lmax, count);
        ui.add_space(14.0);

        if scroll.auto {
            scroll.offset += ui.input(|i| i.stable_dt) * ROLL_SPEED;
            ui.ctx().request_repaint();
        }

        let row_height = ui.text_style_height(&TextStyle::Monospace);
        let gutter = count.to_string().len();
        let output = ScrollArea::vertical()
            .auto_shrink(false)
            .vertical_scroll_offset(scroll.offset)
            .show_rows(ui, row_height, count, |ui, rows| {
                for i in rows {
                    term_row(ui, coeffs, i, gutter);
                }
            });

        // Roll over at the end; any other mismatch means the user scrolled: take over.
        let end = (output.content_size.y - output.inner_rect.height()).max(0.0);
        if scroll.auto && scroll.offset >= end {
            scroll.offset = 0.0;
        } else if (output.state.clamped_offset().y - scroll.offset).abs() > 0.5 {
            scroll.auto = false;
            scroll.offset = output.state.clamped_offset().y;
        }
    });
}

/// The closed form, the symbol legend and the term count.
fn header(ui: &mut Ui, lmax: usize, count: usize) {
    ui.label(
        RichText::new(formula::DEFINITION)
            .size(22.0)
            .color(theme::ACCENT),
    );
    ui.label(RichText::new(formula::LEGEND).color(theme::MUTED));
    ui.add_space(6.0);
    ui.label(
        RichText::new(format!(
            "L = {lmax}: {count} terms, each written out to full f64 precision"
        ))
        .color(egui::Color32::from_gray(200)),
    );
}

/// One numbered term.
fn term_row(ui: &mut Ui, coeffs: &Coeffs, index: usize, gutter: usize) {
    let term = formula::term(coeffs, index);
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(format!("{index:>gutter$}"))
                .monospace()
                .color(theme::MUTED),
        );
        ui.label(
            RichText::new(term.to_string())
                .monospace()
                .color(egui::Color32::from_gray(214)),
        );
    });
}
