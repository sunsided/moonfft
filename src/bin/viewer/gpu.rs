//! GPU globe: a WGSL ray tracer (`globe.wgsl`) drawn through an egui-wgpu paint callback.
//!
//! [`install`] creates the pipeline once and stores it in egui-wgpu's callback resources.
//! [`upload`] replaces the terrain texture whenever a new synthesis arrives. Each frame,
//! [`callback`] queues a [`GlobeCallback`] that writes the uniforms and draws one triangle.
//!
//! ```mermaid
//! sequenceDiagram
//!     App->>GlobeGpu: upload(terrain) on new synthesis
//!     App->>egui: paint callback(uniforms) every frame
//!     egui->>GlobeCallback: prepare: write uniforms
//!     egui->>GlobeCallback: paint: draw 3 vertices
//! ```

use eframe::egui;
use eframe::egui_wgpu::{
    self, CallbackResources, CallbackTrait, RenderState, ScreenDescriptor, wgpu,
};
use half::f16;

use crate::render::{Look, View};
use crate::terrain::Terrain;

/// Most palette stops the shader accepts.
const MAX_STOPS: usize = 8;

/// Uniform block, laid out to match `Uniforms` in `globe.wgsl` (16-byte aligned rows).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    /// Columns of the view-to-body rotation, `w` unused.
    rot: [[f32; 4]; 3],
    /// Unit vector towards the sun in view space, `w` unused.
    sun: [f32; 4],
    /// Callback rect in framebuffer pixels: left, top, width, height.
    viewport: [f32; 4],
    /// Zoom, relief exaggeration, palette stop count, 1 if the target is sRGB.
    params: [f32; 4],
    /// Synthetic detail: largest crater cell on the unit sphere (π/L), 1 if enabled.
    detail: [f32; 4],
    /// Heights in metres of the first and last palette stop; `z`, `w` unused.
    range: [f32; 4],
    /// Linear-light palette stops, `w` unused; only the first `params[2]` are used.
    stops: [[f32; 4]; MAX_STOPS],
}

/// Pipeline and terrain texture, kept in egui-wgpu's callback resources.
struct GlobeGpu {
    /// The ray-tracing pipeline.
    pipeline: wgpu::RenderPipeline,
    /// Layout of [`Self::bind_group`]: uniforms, terrain texture, sampler.
    layout: wgpu::BindGroupLayout,
    /// Uniform buffer written every frame.
    uniforms: wgpu::Buffer,
    /// Bilinear sampler, repeating in longitude, clamped at the poles.
    sampler: wgpu::Sampler,
    /// Bindings for the current terrain; `None` until the first upload.
    bind_group: Option<wgpu::BindGroup>,
    /// Whether the render target encodes sRGB itself.
    srgb_target: bool,
}

/// Creates the globe pipeline and registers it with the egui-wgpu renderer.
pub fn install(state: &RenderState) {
    let device = &state.device;
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("globe"),
        source: wgpu::ShaderSource::Wgsl(include_str!("globe.wgsl").into()),
    });
    let layout = bind_group_layout(device);
    let pipeline = pipeline(device, &shader, &layout, state.target_format);
    let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("globe uniforms"),
        size: std::mem::size_of::<Uniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("terrain"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });

    let gpu = GlobeGpu {
        pipeline,
        layout,
        uniforms,
        sampler,
        bind_group: None,
        srgb_target: state.target_format.is_srgb(),
    };
    state.renderer.write().callback_resources.insert(gpu);
}

/// Bind group layout: uniforms (0), filterable float texture (1), filtering sampler (2).
fn bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty,
        count: None,
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("globe"),
        entries: &[
            entry(
                0,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            ),
            entry(
                1,
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
            ),
            entry(
                2,
                wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            ),
        ],
    })
}

/// Full-screen-triangle pipeline drawing into egui's colour target, no depth, no blending.
fn pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::BindGroupLayout,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("globe"),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("globe"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(format.into())],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

/// Uploads `terrain` as an `Rgba16Float` texture (height, east slope, north slope) and rebinds.
pub fn upload(state: &RenderState, terrain: &Terrain) {
    let (height, east, north) = terrain.fields();
    let texels: Vec<u16> = height
        .iter()
        .zip(east)
        .zip(north)
        .flat_map(|((h, e), n)| [*h, *e, *n, 0.0].map(|v| f16::from_f32(v).to_bits()))
        .collect();
    let size = wgpu::Extent3d {
        width: u32::try_from(terrain.cols()).expect("texture width fits u32"),
        height: u32::try_from(terrain.rows()).expect("texture height fits u32"),
        depth_or_array_layers: 1,
    };
    let texture = state.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("terrain"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    state.queue.write_texture(
        texture.as_image_copy(),
        bytemuck::cast_slice(&texels),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(size.width * 8),
            rows_per_image: Some(size.height),
        },
        size,
    );

    let mut renderer = state.renderer.write();
    let gpu: &mut GlobeGpu = renderer
        .callback_resources
        .get_mut()
        .expect("install() ran at startup");
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    gpu.bind_group = Some(state.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("globe"),
        layout: &gpu.layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: gpu.uniforms.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(&gpu.sampler),
            },
        ],
    }));
}

/// What the globe shader needs besides look and view.
#[derive(Debug, Clone, Copy)]
pub struct Frame {
    /// Callback rect in points.
    pub rect: egui::Rect,
    /// Physical pixels per point.
    pub pixels_per_point: f32,
    /// Full degree of the loaded model (not the current truncation): synthetic craters start
    /// below the resolution of the source data, so truncation stays visible.
    pub lmax: usize,
    /// Whether to add synthetic craters below the model's resolution.
    pub detail: bool,
}

/// Builds the paint callback drawing the globe for `frame`.
pub fn callback(frame: Frame, look: &Look, view: &View) -> egui::PaintCallback {
    let Frame {
        rect,
        pixels_per_point,
        lmax,
        detail,
    } = frame;
    let rot = view.matrix();
    let sun = look.sun();
    let stops = look.palette.linear_stops();
    let (low, high) = look.palette.range();
    let mut uniforms = Uniforms {
        rot: rot.map(|c| pad(c.map(narrow))),
        sun: pad(sun.map(narrow)),
        viewport: [rect.left(), rect.top(), rect.width(), rect.height()]
            .map(|v| v * pixels_per_point),
        #[expect(clippy::cast_precision_loss, reason = "a handful of stops")]
        params: [
            narrow(view.zoom),
            look.exaggeration,
            stops.len() as f32,
            0.0,
        ],
        detail: [
            narrow(std::f64::consts::PI / moonfft::real(lmax.max(1))),
            if detail { 1.0 } else { 0.0 },
            0.0,
            0.0,
        ],
        range: [low, high, 0.0, 0.0],
        stops: [[0.0; 4]; MAX_STOPS],
    };
    for (slot, stop) in uniforms.stops.iter_mut().zip(stops) {
        *slot = pad(stop);
    }

    egui_wgpu::Callback::new_paint_callback(rect, GlobeCallback { uniforms })
}

/// Narrows an f64 to f32 for the GPU.
#[expect(clippy::cast_possible_truncation, reason = "GPU math is f32")]
fn narrow(v: f64) -> f32 {
    v as f32
}

/// Pads a 3-vector to the 16-byte rows WGSL uniforms use.
fn pad(v: [f32; 3]) -> [f32; 4] {
    [v[0], v[1], v[2], 0.0]
}

/// One frame's globe draw.
struct GlobeCallback {
    /// Uniforms for this frame; the sRGB flag is filled in during `prepare`.
    uniforms: Uniforms,
}

impl CallbackTrait for GlobeCallback {
    fn prepare(
        &self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen: &ScreenDescriptor,
        _encoder: &mut wgpu::CommandEncoder,
        resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if let Some(gpu) = resources.get::<GlobeGpu>() {
            let mut uniforms = self.uniforms;
            uniforms.params[3] = if gpu.srgb_target { 1.0 } else { 0.0 };
            queue.write_buffer(&gpu.uniforms, 0, bytemuck::bytes_of(&uniforms));
        }

        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        resources: &CallbackResources,
    ) {
        let Some(gpu) = resources.get::<GlobeGpu>() else {
            return;
        };
        let Some(bind_group) = &gpu.bind_group else {
            return;
        };
        render_pass.set_pipeline(&gpu.pipeline);
        render_pass.set_bind_group(0, bind_group, &[]);
        render_pass.draw(0..3, 0..1);
    }
}
