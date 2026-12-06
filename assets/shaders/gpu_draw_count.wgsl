// Writes the draw counts read by `GpuDrawCount` entities: word 0 for the
// indexed grid, word 1 for the non-indexed one. Each card is two triangles,
// so `cards` cards are `6 * cards` indices (or vertices).

struct Params {
    // The number of cards to draw this frame.
    cards: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> counts: array<u32>;

@compute @workgroup_size(1)
fn main() {
    counts[0] = 6u * params.cards;
    counts[1] = 6u * params.cards;
    // The instance mode's entity reads word 2 + the view's offset: word 6 in
    // the camera's passes (offset 4), word 3 in the sun's cascades (offset 1).
    // Word 2 itself (offset 0) draws nothing.
    counts[2] = 0u;
    counts[3] = params.cards / 2u;
    counts[6] = params.cards;
}
