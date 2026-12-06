//! Draws a GPU-chosen part of a mesh with [`GpuDrawCount`].
//!
//! Two grids of cards share one layout: the left mesh is indexed, the right one
//! is not. Each entity carries a [`GpuDrawCount`] whose word in the
//! [`GpuDrawCountBuffer`] a compute pass writes every frame, before mesh
//! preprocessing builds the indirect draws. The entities draw only the first
//! `6 * cards` indices (or vertices) in every pass: the depth and motion vector
//! prepasses, the main pass and the sun's shadow maps.
//!
//!
//! A third entity uses the instance mode (`GpuDrawCount::instances(2)`): its
//! mesh is one card, drawn `counts[2 + offset]` times, where `offset` is the
//! view's `GpuDrawCountViewOffset`: the camera has offset 4 (word 6: `cards`
//! cards), the sun's cascades offset 1 (word 3: half as many), so its shadow
//! shows half of its cards. Its material's vertex shader places each instance
//! from the low bits of `instance_index` and colors it by the mesh tag, which
//! also carries the view's offset (orange = tag 4, magenta = wrong).
//!
//! Run with `-- --cards N` to fix the count and save a screenshot to
//! `gpu_draw_count-N.png` after a few frames, then exit.

use bevy::{
    asset::RenderAssetUsages,
    core_pipeline::prepass::{DepthPrepass, MotionVectorPrepass},
    mesh::{Indices, PrimitiveTopology},
    pbr::{
        GpuDrawCount, GpuDrawCountBuffer, GpuDrawCountCascadeOffsets, GpuDrawCountViewOffset,
        Material, MaterialPlugin,
    },
    shader::ShaderRef,
    prelude::*,
    render::{
        extract_resource::{ExtractResource, ExtractResourcePlugin},
        render_resource::{
            binding_types::{storage_buffer, uniform_buffer},
            *,
        },
        renderer::{RenderContext, RenderDevice, RenderGraph, RenderGraphSystems, RenderQueue},
        view::screenshot::{save_to_disk, Screenshot},
        Render, RenderApp, RenderStartup, RenderSystems,
    },
};

const SHADER_ASSET_PATH: &str = "shaders/gpu_draw_count.wgsl";

/// Cards per grid side.
const SIDE: u32 = 16;
const CARDS: u32 = SIDE * SIDE;

fn main() {
    let fixed = std::env::args()
        .skip_while(|arg| arg != "--cards")
        .nth(1)
        .and_then(|value| value.parse::<u32>().ok());
    App::new()
        .add_plugins((
            DefaultPlugins,
            ExtractResourcePlugin::<DrawCountParams>::default(),
            DrawCountComputePlugin,
            MaterialPlugin::<InstanceMaterial>::default(),
        ))
        .insert_resource(DrawCountParams {
            cards: CARDS,
            fixed,
        })
        .add_systems(Startup, setup)
        .add_systems(Update, (animate, screenshot_and_exit))
        .run();
}

/// How many cards the compute pass lets each grid draw this frame.
#[derive(Resource, ExtractResource, Clone, Copy)]
#[extract_app(RenderApp)]
struct DrawCountParams {
    cards: u32,
    fixed: Option<u32>,
}

fn animate(time: Res<Time>, mut params: ResMut<DrawCountParams>) {
    params.cards = params.fixed.unwrap_or_else(|| {
        let wave = 0.5 - 0.5 * ops::cos(time.elapsed_secs() * 0.8);
        (wave * CARDS as f32).round() as u32
    });
}

fn screenshot_and_exit(
    mut commands: Commands,
    params: Res<DrawCountParams>,
    time: Res<Time>,
    mut step: Local<u32>,
    mut exit: MessageWriter<AppExit>,
) {
    let Some(cards) = params.fixed else {
        return;
    };
    // Wait for the pipelines to compile before the screenshot.
    let t = time.elapsed_secs();
    if *step == 0 && t > 10.0 {
        *step = 1;
        commands
            .spawn(Screenshot::primary_window())
            .observe(save_to_disk(format!("gpu_draw_count-{cards}.png")));
    }
    if *step == 1 && t > 12.0 {
        *step = 2;
        exit.write(AppExit::Success);
    }
}

/// A `SIDE` x `SIDE` grid of upright cards; card `i` is indices
/// `6 * i .. 6 * i + 6`, so the first `6 * n` indices draw the first `n` cards.
fn card_grid() -> Mesh {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut indices = Vec::new();
    for i in 0..CARDS {
        let x = (i % SIDE) as f32 * 0.25;
        let z = (i / SIDE) as f32 * 0.25;
        let h = 0.15 + 0.1 * ((i * 7 % 5) as f32);
        let base = positions.len() as u32;
        positions.extend([
            [x - 0.08, 0.0, z],
            [x + 0.08, 0.0, z],
            [x + 0.08, h, z],
            [x - 0.08, h, z],
        ]);
        normals.extend([[0.0, 0.0, 1.0]; 4]);
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
    .with_inserted_indices(Indices::U32(indices))
}

/// The instance mode's material: a vertex shader that places each instance.
#[derive(Asset, TypePath, AsBindGroup, Clone)]
struct InstanceMaterial {}

impl Material for InstanceMaterial {
    fn vertex_shader() -> ShaderRef {
        "shaders/gpu_instance_count.wesl".into()
    }
    fn fragment_shader() -> ShaderRef {
        "shaders/gpu_instance_count.wesl".into()
    }
    fn prepass_vertex_shader() -> ShaderRef {
        "shaders/gpu_instance_count.wesl".into()
    }
    fn enable_prepass() -> bool {
        false
    }
}

/// One upright card at the origin.
fn one_card() -> Mesh {
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(
        Mesh::ATTRIBUTE_POSITION,
        vec![
            [-0.08, 0.0, 0.0],
            [0.08, 0.0, 0.0],
            [0.08, 0.2, 0.0],
            [-0.08, 0.2, 0.0],
        ],
    )
    .with_inserted_indices(Indices::U32(vec![0, 1, 2, 0, 2, 3]))
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut instance_materials: ResMut<Assets<InstanceMaterial>>,
) {
    // Word 2: one card in the instance mode, drawn `cards` times. Its bounds
    // are one card's, so keep Bevy from culling it by them.
    commands.spawn((
        Mesh3d(meshes.add(one_card())),
        MeshMaterial3d(instance_materials.add(InstanceMaterial {})),
        Transform::from_xyz(-2.0, 0.0, 0.5),
        GpuDrawCount::instances(2),
        bevy::camera::visibility::NoFrustumCulling,
    ));
    let indexed = meshes.add(card_grid());
    let non_indexed = meshes.add(card_grid().with_duplicated_vertices());
    let material = materials.add(StandardMaterial {
        base_color: Color::srgb(0.3, 0.7, 0.3),
        double_sided: true,
        cull_mode: None,
        ..default()
    });
    // Word 0: the indexed grid; word 1: the non-indexed grid.
    commands.spawn((
        Mesh3d(indexed),
        MeshMaterial3d(material.clone()),
        Transform::from_xyz(-4.2, 0.0, -2.0),
        GpuDrawCount { word: 0 },
    ));
    commands.spawn((
        Mesh3d(non_indexed),
        MeshMaterial3d(material),
        Transform::from_xyz(0.2, 0.0, -2.0),
        GpuDrawCount { word: 1 },
    ));
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::default().mesh().size(12.0, 8.0))),
        MeshMaterial3d(materials.add(Color::srgb(0.6, 0.6, 0.6))),
    ));
    commands.spawn((
        DirectionalLight {
            shadow_maps_enabled: true,
            ..default()
        },
        // The instance-mode entity's word in the cascades: 2 + 1.
        GpuDrawCountCascadeOffsets([1; 4]),
        Transform::from_xyz(-2.0, 4.0, 3.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(0.0, 4.5, 5.5).looking_at(Vec3::new(0.0, 0.0, 0.0), Vec3::Y),
        Msaa::Off,
        // The instance-mode entity's word in the camera's passes: 2 + 4.
        GpuDrawCountViewOffset(4),
        DepthPrepass,
        MotionVectorPrepass,
    ));
}

struct DrawCountComputePlugin;

impl Plugin for DrawCountComputePlugin {
    fn build(&self, app: &mut App) {
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .add_systems(RenderStartup, init_pipeline)
            .add_systems(
                Render,
                prepare_bind_group.in_set(RenderSystems::PrepareBindGroups),
            )
            // Before the cameras' graphs, so before mesh preprocessing builds
            // the indirect draws of any view.
            .add_systems(RenderGraph, write_counts.in_set(RenderGraphSystems::Begin));
    }
}

#[derive(Resource)]
struct DrawCountPipeline {
    layout: BindGroupLayoutDescriptor,
    pipeline: CachedComputePipelineId,
    params: Buffer,
}

#[derive(Resource)]
struct DrawCountBindGroup(BindGroup);

fn init_pipeline(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    pipeline_cache: Res<PipelineCache>,
    render_device: Res<RenderDevice>,
) {
    let layout = BindGroupLayoutDescriptor::new(
        "gpu_draw_count_example",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                uniform_buffer::<UVec4>(false),
                storage_buffer::<Vec<u32>>(false),
            ),
        ),
    );
    let pipeline = pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("gpu_draw_count_example".into()),
        layout: vec![layout.clone()],
        shader: asset_server.load(SHADER_ASSET_PATH),
        ..default()
    });
    let params = render_device.create_buffer(&BufferDescriptor {
        label: Some("gpu_draw_count_example_params"),
        size: 16,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    commands.insert_resource(DrawCountPipeline {
        layout,
        pipeline,
        params,
    });
}

fn prepare_bind_group(
    mut commands: Commands,
    pipeline: Res<DrawCountPipeline>,
    params: Option<Res<DrawCountParams>>,
    counts: Option<Res<GpuDrawCountBuffer>>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    pipeline_cache: Res<PipelineCache>,
) {
    let (Some(params), Some(counts)) = (params, counts) else {
        return;
    };
    render_queue.write_buffer(
        &pipeline.params,
        0,
        bytemuck::cast_slice(&[params.cards, 0, 0, 0]),
    );
    let bind_group = render_device.create_bind_group(
        "gpu_draw_count_example",
        &pipeline_cache.get_bind_group_layout(&pipeline.layout),
        &BindGroupEntries::sequential((
            pipeline.params.as_entire_binding(),
            counts.buffer.as_entire_binding(),
        )),
    );
    commands.insert_resource(DrawCountBindGroup(bind_group));
}

fn write_counts(
    mut render_context: RenderContext,
    pipeline_cache: Res<PipelineCache>,
    pipeline: Res<DrawCountPipeline>,
    bind_group: Option<Res<DrawCountBindGroup>>,
) {
    let (Some(bind_group), Some(compute)) = (
        bind_group,
        pipeline_cache.get_compute_pipeline(pipeline.pipeline),
    ) else {
        return;
    };
    let mut pass = render_context
        .command_encoder()
        .begin_compute_pass(&ComputePassDescriptor {
            label: Some("gpu_draw_count_example"),
            ..default()
        });
    pass.set_bind_group(0, &bind_group.0, &[]);
    pass.set_pipeline(compute);
    pass.dispatch_workgroups(1, 1, 1);
}
