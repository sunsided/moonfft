//! Colours and egui styling: near-black blue panels with a warm sunlit accent.

use eframe::egui::{self, Color32, CornerRadius, Stroke};

/// Warm highlight for active values, the kept spectrum and selections.
pub const ACCENT: Color32 = Color32::from_rgb(238, 196, 122);
/// Faded accent for guide lines.
pub const ACCENT_DIM: Color32 = Color32::from_rgb(120, 98, 64);
/// Secondary text and the discarded part of the spectrum.
pub const MUTED: Color32 = Color32::from_rgb(112, 116, 130);
/// Plot gridlines.
pub const GRID: Color32 = Color32::from_rgb(34, 37, 48);
/// Background of plots and readouts set into the side panel.
pub const INSET: Color32 = Color32::from_rgb(14, 15, 21);
/// Side panel background.
pub const PANEL: Color32 = Color32::from_rgb(20, 21, 29);
/// Central view background; must match the base colour of `render::background`.
pub const SPACE: Color32 = Color32::from_rgb(11, 12, 17);

/// Applies the dark theme to `ctx`.
pub fn apply(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = PANEL;
    visuals.window_fill = PANEL;
    visuals.extreme_bg_color = INSET;
    visuals.faint_bg_color = Color32::from_rgb(26, 28, 37);
    visuals.selection.bg_fill = ACCENT_DIM;
    visuals.selection.stroke = Stroke::new(1.0, ACCENT);
    visuals.hyperlink_color = ACCENT;
    visuals.slider_trailing_fill = true;

    let radius = CornerRadius::same(6);
    for widget in [
        &mut visuals.widgets.noninteractive,
        &mut visuals.widgets.inactive,
        &mut visuals.widgets.hovered,
        &mut visuals.widgets.active,
        &mut visuals.widgets.open,
    ] {
        widget.corner_radius = radius;
    }

    visuals.widgets.inactive.bg_fill = Color32::from_rgb(34, 36, 47);
    visuals.widgets.inactive.weak_bg_fill = Color32::from_rgb(34, 36, 47);
    visuals.widgets.hovered.weak_bg_fill = Color32::from_rgb(48, 50, 64);
    visuals.widgets.active.weak_bg_fill = ACCENT_DIM;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, GRID);

    // Dark always, even when the OS or browser prefers light.
    ctx.set_theme(egui::ThemePreference::Dark);
    ctx.set_visuals_of(egui::Theme::Dark, visuals);
    ctx.all_styles_mut(|style| {
        style.spacing.item_spacing = egui::vec2(8.0, 7.0);
        style.spacing.slider_width = 140.0;
        style.spacing.button_padding = egui::vec2(9.0, 4.0);
    });
}
