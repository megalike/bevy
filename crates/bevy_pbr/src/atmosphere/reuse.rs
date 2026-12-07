//! MPS: opt-in reuse of the atmosphere's view-independent lookup tables ([`AtmosphereSettings::reuse_tables`],
//! default off = every table every frame, as Bevy). With it on:
//! - transmittance and multiscattering are recomputed only when the planet, its medium or the settings changed
//!   (Bevy's change detection at extraction, kept pending until the medium is on the GPU) or their texture changed;
//! - the sky-view table also when a directional light turned by more than [`SUN_STEP_RAD`] or changed its color,
//!   illuminance or disk, or the camera climbed by more than [`ALTITUDE_STEP_M`] or its local up turned by more than
//!   [`SUN_STEP_RAD`] (each against the values it was last computed with);
//! - the aerial-view table every 2nd frame (it follows the camera's pose; the odd frames keep the last result), and
//!   at once when another table was recomputed.
//!
//! A medium asset edited in place under the same id is not seen (MPS builds a new medium for each change).
//!
//! [`AtmosphereSettings::reuse_tables`]: super::AtmosphereSettings::reuse_tables

use std::collections::HashMap;

use bevy_color::ColorToComponents;
use bevy_ecs::{
    component::Component,
    entity::Entity,
    resource::Resource,
    system::{Commands, Query, Res, ResMut},
};
use bevy_math::Vec3;
use bevy_render::{
    render_asset::RenderAssets,
    render_resource::{PipelineCache, TextureId},
    view::ExtractedView,
};

use super::{
    resources::{AtmosphereLutPipelines, AtmosphereTextures, GpuAtmosphere},
    ExtractedAtmosphere,
};
use crate::{ExtractedDirectionalLight, GpuScatteringMedium};

/// The sun or the camera's local up may turn this much before the sky-view table is recomputed (0.1 degree; in a
/// 24-minute day the sun turns this much in 0.4 s).
pub const SUN_STEP_RAD: f32 = 0.1 * core::f32::consts::PI / 180.0;
/// The camera may climb or sink this much before the sky-view table is recomputed.
pub const ALTITUDE_STEP_M: f32 = 10.0;

/// Marks a view whose tables may be reused (extracted from `AtmosphereSettings::reuse_tables`); `inputs_changed`:
/// the planet, its medium or the settings changed this frame.
#[derive(Component)]
pub struct AtmosphereReuseTables {
    pub inputs_changed: bool,
}

/// Which reusable tables the node computes this frame (all four without this component).
#[derive(Component, Clone, Copy)]
pub struct AtmosphereTableWork {
    pub fixed: bool,
    pub sky: bool,
    pub aerial: bool,
}

/// One directional light as the sky-view table sees it.
#[derive(Clone, Copy, PartialEq)]
struct Sun {
    direction: Vec3,
    color: [f32; 4],
    illuminance: f32,
    disk: (f32, f32),
}

/// What a view's reused tables were last computed from.
struct Computed {
    fixed_pending: bool,
    fixed_textures: (TextureId, TextureId),
    sky_texture: TextureId,
    radius: f32,
    up: Vec3,
    suns: Vec<Sun>,
}

#[derive(Resource, Default)]
pub struct AtmosphereTableCache(HashMap<Entity, Computed>, u32);

pub(super) fn prepare_atmosphere_table_work(
    views: Query<(
        Entity,
        &ExtractedView,
        &ExtractedAtmosphere,
        &GpuAtmosphere,
        &AtmosphereTextures,
        &AtmosphereReuseTables,
    )>,
    lights: Query<&ExtractedDirectionalLight>,
    gpu_media: Res<RenderAssets<GpuScatteringMedium>>,
    pipeline_cache: Res<PipelineCache>,
    pipelines: Option<Res<AtmosphereLutPipelines>>,
    mut cache: ResMut<AtmosphereTableCache>,
    mut commands: Commands,
) {
    // The tables node draws nothing until its four pipelines are compiled (the first frames of a process); a table
    // recorded as computed in such a frame would stay empty (a black sky) until its inputs change. Record nothing then.
    let pipelines_ready = pipelines.is_some_and(|p| {
        [p.transmittance_lut, p.multiscattering_lut, p.sky_view_lut, p.aerial_view_lut]
            .into_iter()
            .all(|id| pipeline_cache.get_compute_pipeline(id).is_some())
    });
    if !pipelines_ready {
        for (entity, ..) in &views {
            commands.entity(entity).insert(AtmosphereTableWork { fixed: true, sky: true, aerial: true });
        }
        return;
    }
    let suns: Vec<Sun> = lights
        .iter()
        .map(|light| Sun {
            direction: light.transform.forward().as_vec3(),
            color: light.color.to_f32_array(),
            illuminance: light.illuminance,
            disk: (light.sun_disk_angular_size, light.sun_disk_intensity),
        })
        .collect();
    let sin_step = SUN_STEP_RAD.sin();
    let turned = |a: Vec3, b: Vec3| a.cross(b).length() > sin_step || a.dot(b) < 0.0;

    cache.1 = cache.1.wrapping_add(1);
    let even_frame = cache.1 % 2 == 0;
    let mut seen = Vec::new();
    for (entity, view, extracted, atmosphere, textures, reuse) in &views {
        seen.push(entity);
        let cam_atmo = atmosphere
            .world_to_atmosphere
            .transform_point3(view.world_from_view.translation());
        let radius = cam_atmo.length();
        let up = cam_atmo.try_normalize().unwrap_or(Vec3::Y);
        let fixed_textures = (
            textures.transmittance_lut.texture.id(),
            textures.multiscattering_lut.texture.id(),
        );
        let sky_texture = textures.sky_view_lut.texture.id();
        let medium_ready = gpu_media.get(extracted.medium).is_some();

        let (fixed, sky, pending) = match cache.0.get_mut(&entity) {
            Some(last) => {
                last.fixed_pending |= reuse.inputs_changed;
                let fixed =
                    (last.fixed_pending && medium_ready) || last.fixed_textures != fixed_textures;
                let sky = fixed
                    || last.sky_texture != sky_texture
                    || (radius - last.radius).abs() > ALTITUDE_STEP_M
                    || turned(up, last.up)
                    || last.suns.len() != suns.len()
                    || last.suns.iter().zip(&suns).any(|(a, b)| {
                        turned(a.direction, b.direction)
                            || (a.color, a.illuminance, a.disk) != (b.color, b.illuminance, b.disk)
                    });
                (fixed, sky, last.fixed_pending)
            }
            None => (true, true, true),
        };
        if sky {
            // Still pending if the medium is not on the GPU yet (the node then draws nothing new from it).
            let fixed_pending = (pending && !fixed) || !medium_ready;
            let computed = Computed {
                fixed_pending,
                fixed_textures,
                sky_texture,
                radius,
                up,
                suns: suns.clone(),
            };
            cache.0.insert(entity, computed);
        }
        commands.entity(entity).insert(AtmosphereTableWork {
            fixed,
            sky,
            aerial: even_frame || sky,
        });
    }
    cache.0.retain(|entity, _| seen.contains(entity));
}
