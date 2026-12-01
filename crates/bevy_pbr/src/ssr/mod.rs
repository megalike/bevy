//! Screen space reflections implemented via raymarching.

use core::ops::Range;

use bevy_app::{App, Plugin, PostUpdate};
use bevy_asset::{AssetServer, Handle};
use bevy_core_pipeline::{
    core_3d::{
        main_opaque_pass_3d, main_transparent_pass_3d, ForwardSsrGBuffer, ViewSsrGBuffer,
        DEPTH_PREPASS_TEXTURE_SUPPORTED,
    },
    prepass::{DeferredPrepass, DepthPrepass},
    schedule::{Core3d, Core3dSystems},
    FullscreenShader,
};
use bevy_derive::{Deref, DerefMut};
use bevy_ecs::{
    change_detection::DetectChangesMut,
    component::Component,
    entity::Entity,
    lifecycle::RemovedComponents,
    query::{Has, QueryItem, With, Without},
    reflect::ReflectComponent,
    resource::Resource,
    schedule::IntoScheduleConfigs as _,
    system::{lifetimeless::Read, Commands, Query, Res, ResMut},
};
use bevy_reflect::{std_traits::ReflectDefault, Reflect};
use bevy_render::{
    diagnostic::RecordDiagnostics,
    extract_component::{ExtractComponent, ExtractComponentPlugin},
    render_asset::RenderAssets,
    render_resource::{
        binding_types, AddressMode, BindGroupEntries, BindGroupLayoutDescriptor,
        BindGroupLayoutEntries, CachedRenderPipelineId, ColorTargetState, ColorWrites,
        DynamicUniformBuffer, FilterMode, FragmentState, Operations, PipelineCache,
        RenderPassColorAttachment, RenderPassDescriptor, RenderPipelineDescriptor, Sampler,
        SamplerBindingType, SamplerDescriptor, ShaderStages, ShaderType, SpecializedRenderPipeline,
        SpecializedRenderPipelines, TextureFormat, TextureSampleType, TextureViewDescriptor,
        TextureViewDimension,
    },
    renderer::{RenderAdapter, RenderContext, RenderDevice, RenderQueue, ViewQuery},
    sync_component::SyncComponent,
    texture::GpuImage,
    view::{ExtractedView, Msaa, ViewTarget},
    GpuResourceAppExt, Render, RenderApp, RenderStartup, RenderSystems,
};
use bevy_shader::{load_shader_library, Shader};
use bevy_utils::{once, prelude::default};
use tracing::info;

use crate::{
    atmosphere::node::render_sky, binding_arrays_are_usable, deferred::deferred_lighting,
    main_transmissive_pass_3d, Bluenoise, MeshPipelineSystems, MeshPipelineViewLayoutKey,
    MeshPipelineViewLayouts, MeshViewBindGroup, ViewKeyCache,
};

/// Enables screen-space reflections for a camera.
///
/// Screen-space reflections read the surface data of the deferred prepass
/// ([`ScreenSpaceReflectionsMode::Deferred`]) or, for forward-rendered views, a
/// packed G-buffer the main opaque pass writes ([`ScreenSpaceReflectionsMode::ForwardMrt`]).
pub struct ScreenSpaceReflectionsPlugin;

/// Where screen-space reflections take the surface data of the receivers.
///
/// MPS: the forward mode exists for a forward material that is too expensive to
/// evaluate a second time in a prepass. The mode is also extracted onto the
/// render-world view.
#[derive(Clone, Copy, Component, Debug, Default, PartialEq, Eq, Hash, Reflect)]
#[reflect(Component, Default, Clone, PartialEq)]
pub enum ScreenSpaceReflectionsMode {
    /// Bevy's deferred renderer: the receivers come from the deferred prepass'
    /// G-buffer, and the reflections are composed before the main opaque pass.
    /// The [`DeferredPrepass`] component is inserted automatically, but
    /// deferred rendering itself is not automatically enabled.
    #[default]
    Deferred,
    /// Forward rendering: the main opaque pass writes a packed G-buffer as a
    /// second color target ([`ForwardSsrGBuffer`], inserted automatically) and
    /// the reflections are composed after it. Every material drawn in that
    /// pass writes valid receiver data or zero (see `forward_io.wesl`); forward
    /// materials keep their environment specular, which a hit replaces.
    ForwardMrt,
}

/// Add this component to a camera to enable *screen-space reflections* (SSR).
///
/// Screen-space reflections need the [`DepthPrepass`] component (inserted
/// automatically) and, by [`ScreenSpaceReflectionsMode`], either the
/// [`DeferredPrepass`] or the [`ForwardSsrGBuffer`] component, which
/// [`manage_ssr_prerequisites`] inserts and removes with the mode; a
/// prerequisite the application inserted itself is left alone.
///
/// Enable the `bluenoise_texture` feature to improve the quality of noise on rough reflections.
///
/// As with all screen-space techniques, SSR can only reflect objects on screen.
/// When objects leave the camera, they will disappear from reflections.
/// An alternative that doesn't suffer from this problem is the combination of
/// a [`LightProbe`](bevy_light::LightProbe) and [`EnvironmentMapLight`](bevy_light::EnvironmentMapLight).
/// The advantage of SSR is that it can reflect all objects, not just static ones.
///
/// SSR is an approximation technique and produces artifacts in some situations.
/// Hand-tuning the settings in this component will likely be useful.
///
/// Screen-space reflections are presently unsupported on WebGL 2 because of a
/// bug whereby Naga doesn't generate correct GLSL when sampling depth buffers,
/// which is required for screen-space raymarching.
#[derive(Clone, Component, Reflect)]
#[reflect(Component, Default, Clone)]
#[require(DepthPrepass)]
#[doc(alias = "Ssr")]
pub struct ScreenSpaceReflections {
    /// Where the receivers' surface data comes from; see [`ScreenSpaceReflectionsMode`].
    pub mode: ScreenSpaceReflectionsMode,

    /// The perceptual roughness range over which SSR begins to fade in.
    ///
    /// The first value is the roughness at which SSR begins to appear; the
    /// second value is the roughness at which SSR is fully active.
    pub min_perceptual_roughness: Range<f32>,

    /// The perceptual roughness range over which SSR begins to fade out.
    ///
    /// The first value is the roughness at which SSR begins to fade out; the
    /// second value is the roughness at which SSR is no longer active.
    pub max_perceptual_roughness: Range<f32>,

    /// When marching the depth buffer, we only have 2.5D information and don't
    /// know how thick surfaces are. We shall assume that the depth buffer
    /// fragments are cuboids with a constant thickness defined by this
    /// parameter.
    pub thickness: f32,

    /// The number of steps to be taken at regular intervals to find an initial
    /// intersection. Must not be zero.
    ///
    /// Higher values result in higher-quality reflections, because the
    /// raymarching shader is less likely to miss objects. However, they take
    /// more GPU time.
    pub linear_steps: u32,

    /// Exponent to be applied in the linear part of the march.
    ///
    /// A value of 1.0 will result in equidistant steps, and higher values will
    /// compress the earlier steps, and expand the later ones. This might be
    /// desirable in order to get more detail close to objects.
    ///
    /// For optimal performance, this should be a small unsigned integer, such
    /// as 1 or 2.
    pub linear_march_exponent: f32,

    /// The range over which SSR begins to fade out at the edges of the screen,
    /// in terms of a percentage of the screen dimensions.
    ///
    /// The first value is the percentage from the edge at which SSR is no
    /// longer active; the second value is the percentage at which SSR is fully
    /// active.
    pub edge_fadeout: Range<f32>,

    /// Number of steps in a bisection (binary search) to perform once the
    /// linear search has found an intersection. Helps narrow down the hit,
    /// increasing the chance of the secant method finding an accurate hit
    /// point.
    pub bisection_steps: u32,

    /// Approximate the root position using the secant method—by solving for
    /// line-line intersection between the ray approach rate and the surface
    /// gradient.
    pub use_secant: bool,
}

/// The prerequisite components [`manage_ssr_prerequisites`] inserted on a camera
/// for its [`ScreenSpaceReflections`] mode, so that a mode change or the removal
/// of the settings removes only those, never a component the application
/// supplied itself.
#[derive(Component, Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScreenSpaceReflectionsPrerequisites {
    deferred_prepass: bool,
    forward_ssr_gbuffer: bool,
}

/// Inserts the prepass or G-buffer component a camera's
/// [`ScreenSpaceReflectionsMode`] needs and removes the one it inserted for a
/// previous mode, or for settings that were removed.
pub fn manage_ssr_prerequisites(
    mut commands: Commands,
    mut cameras: Query<(
        Entity,
        &ScreenSpaceReflections,
        Option<&mut ScreenSpaceReflectionsPrerequisites>,
        Has<DeferredPrepass>,
        Has<ForwardSsrGBuffer>,
    )>,
    mut removed: RemovedComponents<ScreenSpaceReflections>,
    orphans: Query<&ScreenSpaceReflectionsPrerequisites, Without<ScreenSpaceReflections>>,
) {
    for (entity, settings, prerequisites, has_deferred, has_forward) in &mut cameras {
        let mut wanted = prerequisites.as_deref().copied().unwrap_or_default();
        let mut entity_commands = commands.entity(entity);
        match settings.mode {
            ScreenSpaceReflectionsMode::Deferred => {
                if wanted.forward_ssr_gbuffer {
                    entity_commands.remove::<ForwardSsrGBuffer>();
                    wanted.forward_ssr_gbuffer = false;
                }
                if !has_deferred {
                    entity_commands.insert(DeferredPrepass);
                    wanted.deferred_prepass = true;
                }
            }
            ScreenSpaceReflectionsMode::ForwardMrt => {
                if wanted.deferred_prepass {
                    entity_commands.remove::<DeferredPrepass>();
                    wanted.deferred_prepass = false;
                }
                if !has_forward {
                    entity_commands.insert(ForwardSsrGBuffer);
                    wanted.forward_ssr_gbuffer = true;
                }
            }
        }
        match prerequisites {
            Some(mut prerequisites) => {
                prerequisites.set_if_neq(wanted);
            }
            None => {
                entity_commands.insert(wanted);
            }
        }
    }
    for entity in removed.read() {
        let Ok(prerequisites) = orphans.get(entity) else {
            continue;
        };
        let mut entity_commands = commands.entity(entity);
        if prerequisites.deferred_prepass {
            entity_commands.remove::<DeferredPrepass>();
        }
        if prerequisites.forward_ssr_gbuffer {
            entity_commands.remove::<ForwardSsrGBuffer>();
        }
        entity_commands.remove::<ScreenSpaceReflectionsPrerequisites>();
    }
}

/// A version of [`ScreenSpaceReflections`] for upload to the GPU.
///
/// For more information on these fields, see the corresponding documentation in
/// [`ScreenSpaceReflections`].
#[derive(Clone, Copy, Component, ShaderType)]
pub struct ScreenSpaceReflectionsUniform {
    min_perceptual_roughness: f32,
    min_perceptual_roughness_fully_active: f32,
    max_perceptual_roughness_starts_to_fade: f32,
    max_perceptual_roughness: f32,
    edge_fadeout_fully_active: f32,
    edge_fadeout_no_longer_active: f32,
    thickness: f32,
    linear_steps: u32,
    linear_march_exponent: f32,
    bisection_steps: u32,
    /// A boolean converted to a `u32`.
    use_secant: u32,
}

/// Identifies which screen space reflections render pipeline a view needs.
#[derive(Component, Deref, DerefMut)]
pub struct ScreenSpaceReflectionsPipelineId(pub CachedRenderPipelineId);

/// Information relating to the render pipeline for the screen space reflections
/// shader.
#[derive(Resource)]
pub struct ScreenSpaceReflectionsPipeline {
    mesh_view_layouts: MeshPipelineViewLayouts,
    color_sampler: Sampler,
    depth_linear_sampler: Sampler,
    depth_nearest_sampler: Sampler,
    bind_group_layout: BindGroupLayoutDescriptor,
    /// MPS: the forward mode's layout, the deferred one plus the forward G-buffer at binding 5.
    forward_bind_group_layout: BindGroupLayoutDescriptor,
    binding_arrays_are_usable: bool,
    fullscreen_shader: FullscreenShader,
    fragment_shader: Handle<Shader>,
}

/// A GPU buffer that stores the screen space reflection settings for each view.
#[derive(Resource, Default, Deref, DerefMut)]
pub struct ScreenSpaceReflectionsBuffer(pub DynamicUniformBuffer<ScreenSpaceReflectionsUniform>);

/// A component that stores the offset within the
/// [`ScreenSpaceReflectionsBuffer`] for each view.
#[derive(Component, Default, Deref, DerefMut)]
pub struct ViewScreenSpaceReflectionsUniformOffset(u32);

/// Identifies a specific configuration of the SSR pipeline shader.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct ScreenSpaceReflectionsPipelineKey {
    mesh_pipeline_view_key: MeshPipelineViewLayoutKey,
    target_format: TextureFormat,
    /// MPS: the forward mode reads the forward G-buffer and composes after the opaque pass.
    mode: ScreenSpaceReflectionsMode,
}

impl Plugin for ScreenSpaceReflectionsPlugin {
    fn build(&self, app: &mut App) {
        load_shader_library!(app, "raymarch.wesl");

        app.add_plugins(ExtractComponentPlugin::<ScreenSpaceReflections>::default())
            .add_systems(PostUpdate, manage_ssr_prerequisites);

        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };

        render_app
            .init_gpu_resource::<ScreenSpaceReflectionsBuffer>()
            .init_gpu_resource::<SpecializedRenderPipelines<ScreenSpaceReflectionsPipeline>>()
            .add_systems(
                RenderStartup,
                init_screen_space_reflections_pipeline.after(MeshPipelineSystems),
            )
            .add_systems(Render, prepare_ssr_pipelines.in_set(RenderSystems::Prepare))
            .add_systems(
                Render,
                prepare_ssr_settings.in_set(RenderSystems::PrepareResources),
            )
            .add_systems(
                Core3d,
                (
                    screen_space_reflections
                        .after(deferred_lighting)
                        .before(main_opaque_pass_3d)
                        .in_set(Core3dSystems::MainPass),
                    // MPS: the forward mode reflects the shaded opaque frame, before transmission and
                    // transparency; TAA, bloom and tonemapping follow. The sky draws into the same frame
                    // and is reflected too, so the pass runs after it.
                    forward_screen_space_reflections
                        .after(main_opaque_pass_3d)
                        .after(render_sky)
                        .before(main_transmissive_pass_3d)
                        .before(main_transparent_pass_3d)
                        .in_set(Core3dSystems::MainPass),
                ),
            );
    }
}

impl Default for ScreenSpaceReflections {
    // Reasonable default values.
    //
    // These are from
    // <https://gist.github.com/h3r2tic/9c8356bdaefbe80b1a22ae0aaee192db?permalink_comment_id=4552149#gistcomment-4552149>.
    fn default() -> Self {
        Self {
            mode: ScreenSpaceReflectionsMode::default(),
            min_perceptual_roughness: 0.08..0.12,
            max_perceptual_roughness: 0.55..0.6,
            linear_steps: 10,
            bisection_steps: 5,
            use_secant: true,
            thickness: 0.25,
            linear_march_exponent: 1.0,
            edge_fadeout: 0.0..0.0,
        }
    }
}

pub fn screen_space_reflections(
    view: ViewQuery<(
        &ViewTarget,
        &MeshViewBindGroup,
        &ScreenSpaceReflectionsPipelineId,
        &ScreenSpaceReflectionsMode,
    )>,
    pipeline_cache: Res<PipelineCache>,
    ssr_pipeline: Res<ScreenSpaceReflectionsPipeline>,
    bluenoise: Res<Bluenoise>,
    render_images: Res<RenderAssets<GpuImage>>,
    mut ctx: RenderContext,
) {
    let (view_target, view_bind_group, ssr_pipeline_id, mode) = view.into_inner();

    // MPS: the forward mode has its own pass after the opaque pass.
    if *mode != ScreenSpaceReflectionsMode::Deferred {
        return;
    }

    // Grab the render pipeline.
    let Some(render_pipeline) = pipeline_cache.get_render_pipeline(**ssr_pipeline_id) else {
        return;
    };

    // Set up a standard pair of postprocessing textures.
    let postprocess = view_target.post_process_write();

    // Get blue noise texture for SSR.
    let Some(stbn_texture) = render_images.get(&bluenoise.texture) else {
        return;
    };
    let stbn_view = stbn_texture.texture.create_view(&TextureViewDescriptor {
        label: Some("ssr_stbn_view"),
        dimension: Some(TextureViewDimension::D2Array),
        ..default()
    });

    // Create the bind group for this view.
    let ssr_bind_group = ctx.render_device().create_bind_group(
        "SSR bind group",
        &pipeline_cache.get_bind_group_layout(&ssr_pipeline.bind_group_layout),
        &BindGroupEntries::sequential((
            postprocess.source,
            &ssr_pipeline.color_sampler,
            &ssr_pipeline.depth_linear_sampler,
            &ssr_pipeline.depth_nearest_sampler,
            &stbn_view,
        )),
    );

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();

    // Build the SSR render pass.
    let mut render_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some("ssr"),
        color_attachments: &[Some(RenderPassColorAttachment {
            view: postprocess.destination,
            depth_slice: None,
            resolve_target: None,
            ops: Operations::default(),
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    let pass_span = diagnostics.pass_span(&mut render_pass, "ssr");

    // Set bind groups.
    render_pass.set_render_pipeline(render_pipeline);

    render_pass.set_bind_group(0, &view_bind_group.main, &view_bind_group.main_offsets);
    render_pass.set_bind_group(1, &view_bind_group.binding_array, &[]);

    // Perform the SSR render pass.
    render_pass.set_bind_group(2, &ssr_bind_group, &[]);
    render_pass.draw(0..3, 0..1);

    pass_span.end(&mut render_pass);
}

/// MPS: the forward mode's pass. The opaque pass has shaded the frame, with each receiver's
/// environment specular; where a ray hits, the hit's color replaces that receiver's
/// share of the environment term; where it misses or the receiver is invalid, the frame
/// passes through unchanged. Every pixel of the destination is written. Readiness is
/// settled before the post-process write so that an early return cannot leave the view's
/// textures swapped.
pub fn forward_screen_space_reflections(
    view: ViewQuery<(
        &ViewTarget,
        &MeshViewBindGroup,
        &ScreenSpaceReflectionsPipelineId,
        &ScreenSpaceReflectionsMode,
        &ViewSsrGBuffer,
    )>,
    pipeline_cache: Res<PipelineCache>,
    ssr_pipeline: Res<ScreenSpaceReflectionsPipeline>,
    bluenoise: Res<Bluenoise>,
    render_images: Res<RenderAssets<GpuImage>>,
    mut ctx: RenderContext,
) {
    let (view_target, view_bind_group, ssr_pipeline_id, mode, gbuffer) = view.into_inner();

    if *mode != ScreenSpaceReflectionsMode::ForwardMrt {
        return;
    }

    let Some(render_pipeline) = pipeline_cache.get_render_pipeline(**ssr_pipeline_id) else {
        return;
    };
    let Some(stbn_texture) = render_images.get(&bluenoise.texture) else {
        return;
    };
    let stbn_view = stbn_texture.texture.create_view(&TextureViewDescriptor {
        label: Some("ssr_stbn_view"),
        dimension: Some(TextureViewDimension::D2Array),
        ..default()
    });

    let postprocess = view_target.post_process_write();

    let ssr_bind_group = ctx.render_device().create_bind_group(
        "forward SSR bind group",
        &pipeline_cache.get_bind_group_layout(&ssr_pipeline.forward_bind_group_layout),
        &BindGroupEntries::sequential((
            postprocess.source,
            &ssr_pipeline.color_sampler,
            &ssr_pipeline.depth_linear_sampler,
            &ssr_pipeline.depth_nearest_sampler,
            &stbn_view,
            &gbuffer.texture.texture.default_view,
        )),
    );

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();

    let mut render_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some("ssr"),
        color_attachments: &[Some(RenderPassColorAttachment {
            view: postprocess.destination,
            depth_slice: None,
            resolve_target: None,
            ops: Operations::default(),
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    let pass_span = diagnostics.pass_span(&mut render_pass, "ssr");

    render_pass.set_render_pipeline(render_pipeline);
    render_pass.set_bind_group(0, &view_bind_group.main, &view_bind_group.main_offsets);
    render_pass.set_bind_group(1, &view_bind_group.binding_array, &[]);
    render_pass.set_bind_group(2, &ssr_bind_group, &[]);
    render_pass.draw(0..3, 0..1);

    pass_span.end(&mut render_pass);
}

pub fn init_screen_space_reflections_pipeline(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    render_adapter: Res<RenderAdapter>,
    mesh_view_layouts: Res<MeshPipelineViewLayouts>,
    fullscreen_shader: Res<FullscreenShader>,
    asset_server: Res<AssetServer>,
) {
    // Create the bind group layout.
    let bind_group_layout = BindGroupLayoutDescriptor::new(
        "SSR bind group layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::FRAGMENT,
            (
                binding_types::texture_2d(TextureSampleType::Float { filterable: true }),
                binding_types::sampler(SamplerBindingType::Filtering),
                binding_types::sampler(SamplerBindingType::Filtering),
                binding_types::sampler(SamplerBindingType::NonFiltering),
                binding_types::texture_2d_array(TextureSampleType::Float { filterable: false }),
            ),
        ),
    );
    // MPS: the forward mode's layout adds the forward G-buffer.
    let forward_bind_group_layout = BindGroupLayoutDescriptor::new(
        "forward SSR bind group layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::FRAGMENT,
            (
                binding_types::texture_2d(TextureSampleType::Float { filterable: true }),
                binding_types::sampler(SamplerBindingType::Filtering),
                binding_types::sampler(SamplerBindingType::Filtering),
                binding_types::sampler(SamplerBindingType::NonFiltering),
                binding_types::texture_2d_array(TextureSampleType::Float { filterable: false }),
                binding_types::texture_2d(TextureSampleType::Uint),
            ),
        ),
    );

    // Create the samplers we need.

    let color_sampler = render_device.create_sampler(&SamplerDescriptor {
        label: "SSR color sampler".into(),
        address_mode_u: AddressMode::ClampToEdge,
        address_mode_v: AddressMode::ClampToEdge,
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        ..default()
    });

    let depth_linear_sampler = render_device.create_sampler(&SamplerDescriptor {
        label: "SSR depth linear sampler".into(),
        address_mode_u: AddressMode::ClampToEdge,
        address_mode_v: AddressMode::ClampToEdge,
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        ..default()
    });

    let depth_nearest_sampler = render_device.create_sampler(&SamplerDescriptor {
        label: "SSR depth nearest sampler".into(),
        address_mode_u: AddressMode::ClampToEdge,
        address_mode_v: AddressMode::ClampToEdge,
        mag_filter: FilterMode::Nearest,
        min_filter: FilterMode::Nearest,
        ..default()
    });

    commands.insert_resource(ScreenSpaceReflectionsPipeline {
        mesh_view_layouts: mesh_view_layouts.clone(),
        color_sampler,
        depth_linear_sampler,
        depth_nearest_sampler,
        bind_group_layout,
        forward_bind_group_layout,
        binding_arrays_are_usable: binding_arrays_are_usable(&render_device, &render_adapter),
        fullscreen_shader: fullscreen_shader.clone(),
        // Even though ssr was loaded using load_shader_library, we can still access it like a
        // normal embedded asset (so we can use it as both a library or a kernel).
        fragment_shader: asset_server.load("embedded://bevy_pbr/ssr.wesl"),
    });
}

/// Sets up screen space reflection pipelines for each applicable view.
pub fn prepare_ssr_pipelines(
    mut commands: Commands,
    pipeline_cache: Res<PipelineCache>,
    view_key_cache: Res<ViewKeyCache>,
    mut pipelines: ResMut<SpecializedRenderPipelines<ScreenSpaceReflectionsPipeline>>,
    ssr_pipeline: Res<ScreenSpaceReflectionsPipeline>,
    views: Query<
        (
            Entity,
            &ExtractedView,
            &ScreenSpaceReflectionsMode,
            Has<DeferredPrepass>,
            Has<ForwardSsrGBuffer>,
            &Msaa,
        ),
        (With<ScreenSpaceReflectionsUniform>, With<DepthPrepass>),
    >,
) {
    for (entity, extracted_view, mode, has_deferred_prepass, has_forward_gbuffer, msaa) in &views {
        // MPS: each mode needs its own surface data (the forward G-buffer under the same condition as
        // `prepare_ssr_gbuffer_textures`).
        let ready = match mode {
            ScreenSpaceReflectionsMode::Deferred => has_deferred_prepass,
            ScreenSpaceReflectionsMode::ForwardMrt => {
                has_forward_gbuffer && ForwardSsrGBuffer::is_supported(*msaa)
            }
        };
        if !ready {
            commands
                .entity(entity)
                .remove::<ScreenSpaceReflectionsPipelineId>();
            continue;
        }
        let Some(view_key) = view_key_cache.get(&extracted_view.retained_view_entity) else {
            continue;
        };
        // Build the pipeline.
        let pipeline_id = pipelines.specialize(
            &pipeline_cache,
            &ssr_pipeline,
            ScreenSpaceReflectionsPipelineKey {
                mesh_pipeline_view_key: (*view_key).into(),
                target_format: extracted_view.target_format,
                mode: *mode,
            },
        );

        // Note which pipeline ID was used.
        commands
            .entity(entity)
            .insert(ScreenSpaceReflectionsPipelineId(pipeline_id));
    }
}

/// Gathers up screen space reflection settings for each applicable view and
/// writes them into a GPU buffer.
pub fn prepare_ssr_settings(
    mut commands: Commands,
    views: Query<(Entity, &ScreenSpaceReflectionsUniform), With<ExtractedView>>,
    mut ssr_settings_buffer: ResMut<ScreenSpaceReflectionsBuffer>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
) {
    let Some(mut writer) =
        ssr_settings_buffer.get_writer(views.iter().len(), &render_device, &render_queue)
    else {
        return;
    };

    for (view, ssr_uniform) in views.iter() {
        let uniform_offset = writer.write(ssr_uniform);
        commands
            .entity(view)
            .insert(ViewScreenSpaceReflectionsUniformOffset(uniform_offset));
    }
}

impl SyncComponent<RenderApp> for ScreenSpaceReflections {
    type Target = (
        ScreenSpaceReflectionsUniform,
        ScreenSpaceReflectionsMode,
        ViewScreenSpaceReflectionsUniformOffset,
        ScreenSpaceReflectionsPipelineId,
    );
}

impl ExtractComponent<RenderApp> for ScreenSpaceReflections {
    type QueryData = Read<ScreenSpaceReflections>;
    type QueryFilter = ();
    type Out = (ScreenSpaceReflectionsUniform, ScreenSpaceReflectionsMode);

    fn extract_component(settings: QueryItem<'_, '_, Self::QueryData>) -> Option<Self::Out> {
        if !DEPTH_PREPASS_TEXTURE_SUPPORTED {
            once!(info!(
                "Disabling screen-space reflections on this platform because depth textures \
                aren't supported correctly"
            ));
            return None;
        }

        Some((settings.clone().into(), settings.mode))
    }
}

impl SpecializedRenderPipeline for ScreenSpaceReflectionsPipeline {
    type Key = ScreenSpaceReflectionsPipelineKey;

    fn specialize(&self, key: Self::Key) -> RenderPipelineDescriptor {
        let layout = self
            .mesh_view_layouts
            .get_view_layout(key.mesh_pipeline_view_key);
        let forward = key.mode == ScreenSpaceReflectionsMode::ForwardMrt;
        let layout = vec![
            layout.main_layout,
            layout.binding_array_layout,
            if forward {
                self.forward_bind_group_layout.clone()
            } else {
                self.bind_group_layout.clone()
            },
        ];

        let mut shader_defs = vec!["DEPTH_PREPASS".into(), "SCREEN_SPACE_REFLECTIONS".into()];
        if forward {
            // MPS: the receivers come from the forward G-buffer; the occlusion from the view's
            // GTAO texture when it has one.
            shader_defs.push("FORWARD_SSR_MRT".into());
            if key
                .mesh_pipeline_view_key
                .contains(MeshPipelineViewLayoutKey::SCREEN_SPACE_AMBIENT_OCCLUSION)
            {
                shader_defs.push("SCREEN_SPACE_AMBIENT_OCCLUSION".into());
            }
        } else {
            shader_defs.push("DEFERRED_PREPASS".into());
        }

        if key
            .mesh_pipeline_view_key
            .contains(MeshPipelineViewLayoutKey::ENVIRONMENT_MAP)
        {
            shader_defs.push("ENVIRONMENT_MAP".into());
        }

        if self.binding_arrays_are_usable {
            shader_defs.push("MULTIPLE_LIGHT_PROBES_IN_ARRAY".into());
        }

        if key
            .mesh_pipeline_view_key
            .contains(MeshPipelineViewLayoutKey::ATMOSPHERE)
        {
            shader_defs.push("ATMOSPHERE".into());
        }

        if cfg!(feature = "bluenoise_texture") {
            shader_defs.push("BLUE_NOISE_TEXTURE".into());
        }
        if cfg!(feature = "dfg_lut") {
            shader_defs.push("DFG_LUT".into());
        }
        if cfg!(feature = "area_light_luts") {
            shader_defs.push("AREA_LIGHT_LUTS".into());
        }

        #[cfg(not(target_arch = "wasm32"))]
        shader_defs.push("USE_DEPTH_SAMPLERS".into());

        RenderPipelineDescriptor {
            label: Some("SSR pipeline".into()),
            layout,
            vertex: self.fullscreen_shader.to_vertex_state(),
            fragment: Some(FragmentState {
                shader: self.fragment_shader.clone(),
                shader_defs,
                targets: vec![Some(ColorTargetState {
                    format: key.target_format,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                })],
                ..default()
            }),
            ..default()
        }
    }
}

impl From<ScreenSpaceReflections> for ScreenSpaceReflectionsUniform {
    fn from(settings: ScreenSpaceReflections) -> Self {
        Self {
            min_perceptual_roughness: settings.min_perceptual_roughness.start,
            min_perceptual_roughness_fully_active: settings.min_perceptual_roughness.end,
            max_perceptual_roughness_starts_to_fade: settings.max_perceptual_roughness.start,
            max_perceptual_roughness: settings.max_perceptual_roughness.end,
            edge_fadeout_no_longer_active: settings.edge_fadeout.start,
            edge_fadeout_fully_active: settings.edge_fadeout.end,
            thickness: settings.thickness,
            linear_steps: settings.linear_steps,
            linear_march_exponent: settings.linear_march_exponent,
            bisection_steps: settings.bisection_steps,
            use_secant: settings.use_secant as u32,
        }
    }
}
