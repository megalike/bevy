//! MPS: shadow-reach culling of a directional light's cascades, opt-in
//! ([`ShadowReach`]).
//!
//! A cascade's map is only sampled by receivers whose view depth lies in its
//! receiver range: from the previous cascade's far bound times
//! `1 - overlap_proportion` (where the shader starts blending into it) to its
//! own far bound. Bevy's per-cascade test keeps every caster inside the
//! cascade's light-space box with the near plane off, so a near tree also
//! draws into every farther cascade, although its shadow falls only near the
//! camera. With [`ShadowReach`] on the light, a caster is also left out of a
//! cascade when its whole shadow, the capsule swept by its bounding sphere
//! along the light's direction down to [`ShadowReach::floor_y`] (no receiver
//! lies lower), spans view depths outside that range, widened by how far a
//! receiver's lookup reaches sideways in that cascade's map (the normal bias
//! and the filter, in texels). The picture does not change by construction.
//!
//! Not applied: a light at or below the horizon (its shadows run arbitrarily
//! far), casters without bounds or with `NoFrustumCulling`, and the settled
//! casters of a cached far cascade (its static layer outlives the camera's
//! orientation). Soft shadows (PCSS) search wider than the filter: a light
//! that uses them needs a larger [`ShadowReach::filter_texels`].

use bevy_camera::primitives::Aabb;
use bevy_ecs::prelude::*;
use bevy_math::{Affine3A, Vec3A};
use bevy_reflect::prelude::*;
use bevy_transform::components::GlobalTransform;

use crate::cascade::{Cascade, CascadeShadowConfig};

/// Opt-in on a [`DirectionalLight`](crate::DirectionalLight): its cascades
/// skip casters whose shadow cannot fall on a receiver that samples them (see
/// the module docs).
#[derive(Component, Clone, Copy, Debug, PartialEq, Reflect)]
#[reflect(Component, Debug, Clone, PartialEq)]
pub struct ShadowReach {
    /// The lowest world height a shadow can fall on (the scene's lowest
    /// receiver, e.g. its terrain's lowest point), meters.
    pub floor_y: f32,
    /// How far a receiver's lookup reaches sideways in a cascade's map beyond
    /// the light's normal bias, texels of that cascade (the shadow filter's
    /// footprint with room).
    pub filter_texels: f32,
    /// Extra world margin, meters (offset samples such as diffuse
    /// transmission's thickness, rounding).
    pub extra: f32,
}

impl ShadowReach {
    /// A floor with the default margins: 8 texels (Castano 13's +-2.5 and
    /// Jimenez 14's spiral with room) and 1 m.
    pub fn new(floor_y: f32) -> Self {
        Self {
            floor_y,
            filter_texels: 8.0,
            extra: 1.0,
        }
    }
}

/// One view's receiver ranges for a light with [`ShadowReach`].
pub(crate) struct ShadowReachView {
    camera: Vec3A,
    forward: Vec3A,
    light: Vec3A,
    floor_y: f32,
    /// Per cascade: receivers' first view depth, the far bound, the lateral
    /// reach (meters).
    ranges: [[f32; 3]; 8],
    count: usize,
}

impl ShadowReachView {
    pub(crate) fn new(
        reach: &ShadowReach,
        normal_bias: f32,
        light: &GlobalTransform,
        config: &CascadeShadowConfig,
        cascades: &[Cascade],
        camera: &GlobalTransform,
    ) -> Option<Self> {
        let direction = Vec3A::from(light.forward().as_vec3());
        if direction.y >= -0.02 || config.bounds.len() < cascades.len() {
            return None;
        }
        let mut ranges = [[f32::MIN, f32::MAX, 0.0]; 8];
        for (index, cascade) in cascades.iter().enumerate().take(8) {
            let near = if index == 0 {
                f32::MIN
            } else {
                config.bounds[index - 1] * (1.0 - config.overlap_proportion)
            };
            let lateral = (normal_bias + reach.filter_texels) * cascade.texel_size + reach.extra;
            ranges[index] = [near, config.bounds[index], lateral];
        }
        Some(Self {
            camera: camera.translation_vec3a(),
            forward: Vec3A::from(camera.forward().as_vec3()),
            light: direction,
            floor_y: reach.floor_y,
            ranges,
            count: cascades.len().min(8),
        })
    }

    /// The caster's bounding sphere (world center, radius) from its box.
    pub(crate) fn sphere(aabb: &Aabb, world_from_local: &Affine3A) -> (Vec3A, f32) {
        let center = world_from_local.transform_point3a(aabb.center);
        let m = world_from_local.matrix3;
        let half = m.x_axis.abs() * aabb.half_extents.x
            + m.y_axis.abs() * aabb.half_extents.y
            + m.z_axis.abs() * aabb.half_extents.z;
        (center, half.length())
    }

    /// Whether the caster (sphere) can shadow a receiver that samples
    /// `cascade`.
    pub(crate) fn reaches(&self, cascade: usize, (center, radius): (Vec3A, f32)) -> bool {
        if cascade >= self.count {
            return true;
        }
        let [near, far, lateral] = self.ranges[cascade];
        let m = radius + lateral;
        let t = (center.y + m - self.floor_y).max(0.0) / -self.light.y;
        let depth = (center - self.camera).dot(self.forward);
        let along = t * self.light.dot(self.forward);
        !(depth + along.max(0.0) + m < near || depth + along.min(0.0) - m > far)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::{Mat4, Quat, Vec3};
    use bevy_transform::components::Transform;

    fn view(sun: Vec3) -> ShadowReachView {
        let config = CascadeShadowConfig {
            bounds: vec![10.0, 100.0, 1000.0],
            overlap_proportion: 0.2,
            minimum_distance: 0.1,
        };
        let cascade = Cascade {
            world_from_cascade: Mat4::IDENTITY,
            clip_from_cascade: Mat4::IDENTITY,
            clip_from_world: Mat4::IDENTITY,
            texel_size: 0.1,
        };
        let light = GlobalTransform::from(Transform::IDENTITY.looking_to(sun, Vec3::Y));
        // The camera at the origin, looking along -Z.
        let camera = GlobalTransform::from(Transform::from_rotation(Quat::IDENTITY));
        ShadowReachView::new(
            &ShadowReach::new(0.0),
            1.0,
            &light,
            &config,
            &[cascade.clone(), cascade.clone(), cascade],
            &camera,
        )
        .expect("sun above the horizon")
    }

    #[test]
    fn a_near_tree_under_a_high_sun_leaves_the_far_cascades() {
        let v = view(Vec3::new(0.0, -1.0, -0.1));
        let tree = (Vec3A::new(0.0, 5.0, -5.0), 3.0);
        assert!(v.reaches(0, tree) && v.reaches(1, tree));
        // The shadow spans view depths up to about 10.9 m: short of cascade 2's 80 m.
        assert!(!v.reaches(2, tree));
    }

    #[test]
    fn a_long_shadow_toward_the_far_receivers_stays() {
        // A low sun shining away from the camera: the shadow runs ~ 100 m deep.
        let v = view(Vec3::new(0.0, -0.05, -1.0));
        let tree = (Vec3A::new(0.0, 5.0, -5.0), 3.0);
        assert!(v.reaches(2, tree));
    }

    #[test]
    fn a_tree_behind_the_camera_leaves_every_cascade_its_shadow_misses() {
        let v = view(Vec3::new(0.0, -1.0, 0.1));
        let tree = (Vec3A::new(0.0, 5.0, 30.0), 3.0);
        assert!(v.reaches(0, tree));
        assert!(!v.reaches(1, tree) && !v.reaches(2, tree));
    }

    #[test]
    fn the_sphere_holds_the_turned_and_scaled_box() {
        let aabb = Aabb {
            center: Vec3A::new(0.0, 1.0, 0.0),
            half_extents: Vec3A::new(1.0, 2.0, 2.0),
        };
        let at = Affine3A::from_scale_rotation_translation(
            Vec3::splat(2.0),
            Quat::from_rotation_y(0.7),
            Vec3::new(10.0, 0.0, 0.0),
        );
        let (center, radius) = ShadowReachView::sphere(&aabb, &at);
        assert!((center - Vec3A::new(10.0, 2.0, 0.0)).length() < 1e-4);
        // Every corner lies inside.
        for corner in 0..8 {
            let sign = |bit: i32| if corner & bit == 0 { -1.0 } else { 1.0 };
            let local = aabb.center + aabb.half_extents * Vec3A::new(sign(1), sign(2), sign(4));
            assert!((at.transform_point3a(local) - center).length() <= radius + 1e-4);
        }
    }

    #[test]
    fn no_view_for_a_sun_at_the_horizon() {
        let config = CascadeShadowConfig {
            bounds: vec![10.0],
            overlap_proportion: 0.2,
            minimum_distance: 0.1,
        };
        let light = GlobalTransform::from(Transform::IDENTITY.looking_to(Vec3::X, Vec3::Y));
        assert!(ShadowReachView::new(
            &ShadowReach::new(0.0),
            1.0,
            &light,
            &config,
            &[],
            &GlobalTransform::IDENTITY
        )
        .is_none());
    }
}
