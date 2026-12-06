//! Draw counts written by the GPU for opt-in mesh entities.
//!
//! An entity with a [`GpuDrawCount`] draws only the first
//! `min(mesh count, counts[word])` indices (or vertices, for a non-indexed
//! mesh) of its mesh, where `counts` is the [`GpuDrawCountBuffer`] and the
//! application's own GPU passes write `counts[word]`. The cap is applied when
//! `build_indirect_params.wesl` builds the indirect draw parameters, so every
//! phase and view that draws the entity (prepasses, the main pass, shadow
//! views) reads the same word and draws the same range.

use bevy_ecs::reflect::ReflectComponent;
use bevy_ecs::{component::Component, resource::Resource, world::FromWorld, world::World};
use bevy_reflect::{std_traits::ReflectDefault, Reflect};
pub use bevy_render::view::GpuDrawCountViewOffset;
use bevy_render::{
    batching::NoAutomaticBatching,
    extract_component::ExtractComponent,
    RenderApp,
    render_resource::{Buffer, BufferInitDescriptor, BufferUsages},
    renderer::RenderDevice,
};

/// The number of `u32` words in the [`GpuDrawCountBuffer`].
pub const GPU_DRAW_COUNT_WORDS: u32 = 2048;

/// The bit of [`GpuDrawCount::word`] that selects the instance mode (see
/// [`GpuDrawCount::instances`]).
pub const GPU_DRAW_COUNT_INSTANCES_BIT: u32 = 1 << 31;

/// In the instance mode, the draw's `first_instance` is shifted left by this
/// many bits, and the low bits of `instance_index` carry the instance's own
/// index `0..count`: the vertex stage reads
/// `base = instance_index >> GPU_INSTANCE_SHIFT` (the entity's mesh uniform
/// in this view and phase) and `i = instance_index & GPU_INSTANCE_MASK`.
pub const GPU_INSTANCE_SHIFT: u32 = 16;

/// The mask of the instance's own index in `instance_index` in the instance
/// mode; also the largest instance count one such draw can have.
pub const GPU_INSTANCE_MASK: u32 = (1 << GPU_INSTANCE_SHIFT) - 1;

/// Caps the number of indices (or vertices) this mesh entity draws by a count
/// that a GPU pass writes into word [`Self::word`] of the
/// [`GpuDrawCountBuffer`].
///
/// The entity draws `min(mesh index count, counts[word])` indices, or
/// `min(mesh vertex count, counts[word])` vertices for a non-indexed mesh,
/// starting from the mesh's first index. The instance count is unchanged.
///
/// Requirements and limits:
/// - It takes effect only with GPU preprocessing and indirect drawing (the
///   default on desktop); on other paths the whole mesh draws.
/// - The entity is never batched with other entities ([`NoAutomaticBatching`]
///   is required), so the cap applies to it alone.
/// - A word outside the buffer ([`GPU_DRAW_COUNT_WORDS`]) leaves the mesh
///   count unchanged.
/// - Write the word before mesh preprocessing builds the indirect parameters
///   (for example in a render graph node or system that runs before
///   `RenderSystems::Render`'s preprocessing, or in `RenderSystems::PrepareResources`
///   with `RenderQueue::write_buffer`).
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Eq, Reflect)]
#[reflect(Component, Default, Clone, Debug, PartialEq)]
#[require(NoAutomaticBatching)]
pub struct GpuDrawCount {
    /// The index of the `u32` in the [`GpuDrawCountBuffer`] that caps this
    /// entity's draw, or that index with [`GPU_DRAW_COUNT_INSTANCES_BIT`] set
    /// for the instance mode (see [`Self::instances`]).
    pub word: u32,
}

impl GpuDrawCount {
    /// The default mode: the entity draws `min(mesh count, counts[word])`
    /// indices (or vertices) of its mesh, once.
    pub const fn indices(word: u32) -> Self {
        GpuDrawCount { word }
    }

    /// The instance mode: the entity draws its whole mesh
    /// `min(counts[word], GPU_INSTANCE_MASK)` times (zero when Bevy culls the
    /// entity itself in a view). The draw's `first_instance` becomes
    /// `base << GPU_INSTANCE_SHIFT`, where `base` is the index of the entity's
    /// mesh uniform in that view and phase; the entity's vertex shader must
    /// decode `instance_index` (see [`GPU_INSTANCE_SHIFT`]) and place each
    /// instance itself, for example from the application's own buffer of
    /// instances. Bevy's own mesh vertex shaders do not decode it, so use this
    /// mode only with a material that does.
    ///
    /// The mode applies to the early and the late (occlusion) draws alike. A
    /// view and phase whose `base` does not fit in `32 - GPU_INSTANCE_SHIFT`
    /// bits draws nothing (keep such entities in phases with few meshes, for
    /// example camera-only via `NotShadowCaster`).
    pub const fn instances(word: u32) -> Self {
        GpuDrawCount {
            word: word | GPU_DRAW_COUNT_INSTANCES_BIT,
        }
    }

    /// Whether this is the instance mode.
    pub const fn is_instances(&self) -> bool {
        self.word & GPU_DRAW_COUNT_INSTANCES_BIT != 0
    }
}

/// Per-cascade [`GpuDrawCountViewOffset`]s for a directional light's shadow
/// cascade views: cascade `c` of each camera's cascades gets offset `[c]`.
/// Without it the cascades use `0`.
#[derive(Component, ExtractComponent, Clone, Copy, Debug, Default, PartialEq, Eq, Reflect)]
#[reflect(Component, Default, Clone, Debug, PartialEq)]
#[extract_app(RenderApp)]
pub struct GpuDrawCountCascadeOffsets(pub [u32; 4]);

/// The render-world storage buffer of `u32` draw counts read by
/// [`GpuDrawCount`] entities.
///
/// It holds [`GPU_DRAW_COUNT_WORDS`] words, all `u32::MAX` (no cap) until
/// written. Usages: `STORAGE | COPY_DST | COPY_SRC`. Bind it as
/// `var<storage, read_write> counts: array<u32>` (or `atomic<u32>`) in your
/// own compute pass. The buffer is recreated when the render device is
/// recreated, so fetch it each frame rather than caching bind groups forever.
#[derive(Resource, Clone)]
pub struct GpuDrawCountBuffer {
    /// The buffer.
    pub buffer: Buffer,
}

impl FromWorld for GpuDrawCountBuffer {
    fn from_world(world: &mut World) -> Self {
        let render_device = world.resource::<RenderDevice>();
        let contents = vec![u32::MAX; GPU_DRAW_COUNT_WORDS as usize];
        let buffer = render_device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("gpu_draw_count_buffer"),
            contents: bytemuck::cast_slice(&contents),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        });
        GpuDrawCountBuffer { buffer }
    }
}
