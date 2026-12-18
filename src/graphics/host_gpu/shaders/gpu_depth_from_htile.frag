#version 450 core

// Gives the tiles an HTile marks as cleared their depth: 0.0 for the word 0, 1.0 for 0xfffffff0,
// the two clear words a texture read of the depth understands. Other tiles keep theirs.
layout(std430, binding = 0) readonly buffer Htile {
	uint words[];
} htile;
layout(push_constant) uniform Parameters {
	uint base_word;    // first dword of the slice's HTile in the bound range
	uint pitch_blocks; // 32 KiB blocks of 1024x512 pixels in a row
	uint layer;        // array slice: its low bits swizzle the address
} parameters;

// Byte offset of the tile at pixel (x, y) in its block, as the game's own shaders compute it.
uint TileOffset(uint x, uint y) {
	uint offset = ((y << 5) & 0x2f00u) | ((y >> 1) & 0x28u) | (y & 0x80u) |
	              ((x >> 1) & 0x44u) | ((x >> 2) & 0x10u);
	return offset ^ ((x << 5) & 0x4300u) ^ ((x << 4) & 0x1400u) ^ ((x << 6) & 0x800u);
}

uint LayerSwizzle(uint layer) {
	return ((layer << 5) & 0x100u) | ((layer << 7) & 0x200u) | ((layer << 9) & 0x400u) |
	       ((layer << 11) & 0x800u);
}

void main() {
	const uvec2 origin = uvec2(gl_FragCoord.xy) & ~7u;
	const uint  block  = (origin.x >> 10) + parameters.pitch_blocks * (origin.y >> 9);
	const uint  offset = TileOffset(origin.x, origin.y) ^ LayerSwizzle(parameters.layer);
	const uint  word   = htile.words[parameters.base_word + block * 8192u + (offset >> 2)];
	if (word != 0u && word != 0xfffffff0u) discard;
	gl_FragDepth = word == 0u ? 0.0 : 1.0;
}
