#version 450

// The overlay's vertices arrive in clip space (SystemOverlay::ToClipSpace), so that their place on
// screen does not depend on push constants. Outputs match ImGui's own vertex shader.
layout(location = 0) in vec2 position;
layout(location = 1) in vec2 uv;
layout(location = 2) in vec4 color;

layout(location = 0) out struct { vec4 Color; vec2 UV; } Out;

void main() {
	Out.Color   = color;
	Out.UV      = uv;
	gl_Position = vec4(position, 0.0, 1.0);
}
