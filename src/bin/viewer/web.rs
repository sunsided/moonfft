//! Browser entry point: coefficients embedded in the binary, drawn into `<canvas id="moonfft">`.
//!
//! The page (`index.html`, built by Trunk) shows a `#status` line until the app has started,
//! or the error if it cannot.

use eframe::wasm_bindgen::JsCast as _;
use eframe::web_sys;
use moonfft::coeffs::Coeffs;

/// The L=719 model derived from `ldem_16` (`task analyze L=719`), about 4 MB.
const COEFFS: &[u8] = include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/data/moon_719.bin"));

/// Starts the app on the page's canvas.
pub fn start() {
    wasm_bindgen_futures::spawn_local(async {
        let status = document().get_element_by_id("status");
        match run().await {
            Ok(()) => {
                if let Some(status) = status {
                    status.remove();
                }
            }
            Err(e) => {
                if let Some(status) = status {
                    status.set_text_content(Some(&format!("The Moon failed to load: {e}")));
                }
            }
        }
    });
}

/// Decodes the embedded coefficients and hands the canvas to eframe.
async fn run() -> Result<(), String> {
    let canvas = document()
        .get_element_by_id("moonfft")
        .and_then(|e| e.dyn_into::<web_sys::HtmlCanvasElement>().ok())
        .ok_or("no <canvas id=\"moonfft\"> on the page")?;
    let coeffs = Coeffs::from_bytes(COEFFS).map_err(|e| e.to_string())?;

    eframe::WebRunner::new()
        .start(
            canvas,
            options(),
            Box::new(|cc| crate::create_app(cc, coeffs, None)),
        )
        .await
        .map_err(|e| format!("{e:?}"))
}

/// Web options that render through WebGL2 only.
///
/// WebGPU is skipped on purpose: Chrome's WebGPU on Linux/Vulkan can fail at device creation
/// (`VK_ERROR_OUT_OF_DEVICE_MEMORY`) and leave a black canvas, and the globe shader needs
/// nothing WebGL2 lacks.
fn options() -> eframe::WebOptions {
    let mut setup = eframe::egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    setup.instance_descriptor.backends = eframe::wgpu::Backends::GL;

    eframe::WebOptions {
        wgpu_options: eframe::egui_wgpu::WgpuConfiguration {
            wgpu_setup: eframe::egui_wgpu::WgpuSetup::CreateNew(setup),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// The page's document.
///
/// # Panics
///
/// Panics outside a browser window, where the viewer cannot run anyway.
fn document() -> web_sys::Document {
    web_sys::window()
        .and_then(|w| w.document())
        .expect("running in a browser page")
}
