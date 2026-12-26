#version 450
#extension GL_ARB_shader_viewport_layer_array : require

// One instance per slice of a color target: covers the slice whose predicate is set with that
// slot's color, and nothing where none is. See BlitHelper::ClearColorSlices.
layout(std430, set = 0, binding = 0) readonly buffer Predicates { uint data[]; } predicates;

const uint Slots = 8u; // TileManager::ColorClearSlots

layout(push_constant, std430) uniform Clear { vec4 colors[Slots]; } clear;

layout(location = 0) flat out vec4 color;

void main() {
	const uint base = uint(gl_InstanceIndex) * Slots;
	uint       slot = 0u;
	while (slot < Slots && predicates.data[base + slot] == 0u) {
		slot++;
	}
	const bool hit      = slot < Slots;
	const vec2 position = vec2(float((gl_VertexIndex & 1) << 2), float((gl_VertexIndex & 2) << 1));
	// All three corners in one point outside the view: no pixels.
	gl_Position = hit ? vec4(position - vec2(1.0), 0.0, 1.0) : vec4(-2.0, -2.0, 0.0, 1.0);
	gl_Layer    = gl_InstanceIndex;
	color       = clear.colors[hit ? slot : 0u];
}
