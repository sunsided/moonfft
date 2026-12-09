//! Globe rotation: dragging, flick momentum and auto-spin.
//!
//! While the globe is dragged, the angular velocity is tracked with exponential smoothing.
//! On release, a flick faster than [`MOMENTUM_THRESHOLD`] becomes the new spin: its yaw rate
//! keeps turning the globe, and its pitch rate coasts out over about half a second. A slow
//! release just stops the globe.

use crate::render::View;

/// Auto-spin rate before any flick, radians per second.
const DEFAULT_RATE: f64 = 0.08;

/// Release speed above which a drag keeps its momentum, radians per second.
const MOMENTUM_THRESHOLD: f64 = 0.25;

/// Fastest spin a flick can start, radians per second.
const MAX_RATE: f64 = 6.0;

/// Smoothing time of the tracked drag velocity, seconds.
const VELOCITY_SMOOTHING: f64 = 0.06;

/// Decay time of coasting pitch momentum, seconds.
const PITCH_DECAY: f64 = 0.5;

/// Pitch limit just short of the poles, radians.
const MAX_PITCH: f64 = 1.55;

/// Rotation state of the globe camera.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spin {
    /// Whether the globe turns by itself at [`Self::yaw_rate`].
    pub enabled: bool,
    /// Auto-spin rate in radians per second; sign is the direction.
    yaw_rate: f64,
    /// Coasting pitch rate in radians per second, decaying to zero.
    pitch_rate: f64,
    /// Smoothed `(yaw, pitch)` velocity of the current drag, radians per second.
    drag_velocity: [f64; 2],
}

impl Default for Spin {
    fn default() -> Self {
        Self {
            enabled: true,
            yaw_rate: DEFAULT_RATE,
            pitch_rate: 0.0,
            drag_velocity: [0.0; 2],
        }
    }
}

impl Spin {
    /// Turns `view` by a drag step of `(d_yaw, d_pitch)` radians taken over `dt` seconds.
    pub fn drag(&mut self, view: &mut View, d_yaw: f64, d_pitch: f64, dt: f64) {
        self.enabled = false;
        self.pitch_rate = 0.0;
        view.yaw += d_yaw;
        view.pitch = (view.pitch + d_pitch).clamp(-MAX_PITCH, MAX_PITCH);
        if dt > 0.0 {
            let blend = 1.0 - (-dt / VELOCITY_SMOOTHING).exp();
            for (v, step) in self.drag_velocity.iter_mut().zip([d_yaw, d_pitch]) {
                *v += (step / dt - *v) * blend;
            }
        }
    }

    /// Ends a drag: a fast enough release keeps its momentum, a slow one stops the globe.
    pub fn release(&mut self) {
        let [yaw, pitch] = std::mem::take(&mut self.drag_velocity);
        if yaw.hypot(pitch) > MOMENTUM_THRESHOLD {
            self.enabled = true;
            self.yaw_rate = yaw.clamp(-MAX_RATE, MAX_RATE);
            self.pitch_rate = pitch.clamp(-MAX_RATE, MAX_RATE);
        }
    }

    /// Advances spin and coasting by `dt` seconds; returns whether motion continues.
    pub fn advance(&mut self, view: &mut View, dt: f64) -> bool {
        if self.enabled {
            view.yaw += self.yaw_rate * dt;
        }

        if self.pitch_rate != 0.0 {
            view.pitch += self.pitch_rate * dt;
            let pinned = view.pitch.abs() >= MAX_PITCH;
            view.pitch = view.pitch.clamp(-MAX_PITCH, MAX_PITCH);
            self.pitch_rate *= (-dt / PITCH_DECAY).exp();
            if pinned || self.pitch_rate.abs() < 1e-3 {
                self.pitch_rate = 0.0;
            }
        }

        self.enabled || self.pitch_rate != 0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A view at the origin.
    fn view() -> View {
        View {
            yaw: 0.0,
            pitch: 0.0,
            zoom: 1.0,
        }
    }

    /// Drags at a steady `rate` (yaw, rad/s) for half a second at 60 fps.
    fn steady_drag(spin: &mut Spin, view: &mut View, rate: f64) {
        let dt = 1.0 / 60.0;
        for _ in 0..30 {
            spin.drag(view, rate * dt, 0.0, dt);
        }
    }

    #[test]
    fn fast_release_keeps_momentum() {
        let (mut spin, mut v) = (Spin::default(), view());
        steady_drag(&mut spin, &mut v, -2.0);
        spin.release();
        assert!(spin.enabled);
        assert!((spin.yaw_rate + 2.0).abs() < 0.01, "rate {}", spin.yaw_rate);

        let before = v.yaw;
        spin.advance(&mut v, 0.5);
        assert!(v.yaw < before, "keeps turning in the flick direction");
    }

    #[test]
    fn slow_release_stops() {
        let (mut spin, mut v) = (Spin::default(), view());
        steady_drag(&mut spin, &mut v, 0.1);
        spin.release();
        assert!(!spin.enabled);
        assert!(!spin.advance(&mut v, 0.1));
    }

    #[test]
    fn holding_still_before_release_stops() {
        let (mut spin, mut v) = (Spin::default(), view());
        steady_drag(&mut spin, &mut v, 3.0);
        for _ in 0..30 {
            spin.drag(&mut v, 0.0, 0.0, 1.0 / 60.0);
        }

        spin.release();
        assert!(!spin.enabled);
    }
}
