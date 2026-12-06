// The instance mode of `GpuDrawCount` (`GpuDrawCount::instances(word)`): the
// entity's one card is drawn `counts[word]` times. `instance_index` carries the
// entity's mesh uniform in the high bits and the instance's own index in the
// low 16 bits; this shader places instance `i` on a grid by itself.
import bevy_pbr::render::mesh_functions::{get_tag, get_world_from_local, mesh_position_local_to_clip};

struct Vertex {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec4<f32>,
};

const GPU_INSTANCE_SHIFT: u32 = 16u;
const GPU_INSTANCE_MASK: u32 = 0xffffu;
const SIDE: u32 = 16u;

@vertex
fn vertex(vertex: Vertex) -> VertexOutput {
    let base = vertex.instance_index >> GPU_INSTANCE_SHIFT;
    let i = vertex.instance_index & GPU_INSTANCE_MASK;
    let cell = vec3<f32>(f32(i % SIDE) * 0.25, 0.6, f32(i / SIDE) * 0.25);
    var out: VertexOutput;
    out.clip_position = mesh_position_local_to_clip(
        get_world_from_local(base),
        vec4<f32>(vertex.position + cell, 1.0),
    );
    // The camera's offset (4) reaches the mesh tag too.
    if (get_tag(base) == 4u) {
        out.color = vec4<f32>(0.8, 0.4 + 0.4 * f32(i % 3u) / 2.0, 0.2, 1.0);
    } else {
        out.color = vec4<f32>(1.0, 0.0, 1.0, 1.0);
    }
    return out;
}

@fragment
fn fragment(@location(0) color: vec4<f32>) -> @location(0) vec4<f32> {
    return color;
}
