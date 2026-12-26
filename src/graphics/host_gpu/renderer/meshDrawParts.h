#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_HOST_GPU_RENDERER_MESHDRAWPARTS_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_HOST_GPU_RENDERER_MESHDRAWPARTS_H_

#include <algorithm>
#include <array>
#include <cstdint>

namespace Libs::Graphics {

// A guest draw that runs as a mesh shader launches one workgroup per batch of primitives. A long
// draw can need more workgroups than the host launches at once; it is then recorded in parts.

struct MeshLaunchLimits {
	uint32_t groups    = 0; // maxMeshWorkGroupCount[0]
	uint32_t instances = 0; // maxMeshWorkGroupCount[1]
	uint32_t total     = 0; // maxMeshWorkGroupTotalCount
};

// The instances one launch can draw. Instance numbers are workgroup IDs, so parts cannot add more.
constexpr uint32_t MeshInstancesPerLaunch(uint32_t instances, const MeshLaunchLimits& limits) {
	return std::min({instances, limits.instances, limits.total});
}

// The workgroups each part takes along x; a draw within the limits is one part. `instances` is
// what MeshInstancesPerLaunch returned.
constexpr uint32_t MeshGroupsPerLaunch(uint32_t groups, uint32_t instances,
                                       const MeshLaunchLimits& limits) {
	if (groups == 0 || instances == 0) {
		return 0;
	}
	const auto most = std::min(limits.groups, limits.total / instances);
	if (groups <= most) {
		return groups;
	}
	// An even number: the winding of a strip follows the parity of its primitives.
	return most > 1u ? most & ~1u : most;
}

// The draw parameters a mesh shader reads as push constants (IR::PushData::MeshDrawDwordCount):
// vertices or indices, first vertex, bytes per index (0 without indices), address of the indices.
using MeshDrawData = std::array<uint32_t, 5>;

// The parameters of the part that starts `vertices` vertices or indices into the draw. The shader
// counts from workgroup 0 in every part.
constexpr MeshDrawData MeshDrawFrom(const MeshDrawData& draw, uint32_t vertices) {
	auto part = draw;
	part[0] -= vertices;
	if (draw[2] == 0) {
		part[1] += vertices;
		return part;
	}
	const auto address = ((static_cast<uint64_t>(draw[4]) << 32u) | draw[3]) +
	                     static_cast<uint64_t>(vertices) * draw[2];
	part[3] = static_cast<uint32_t>(address);
	part[4] = static_cast<uint32_t>(address >> 32u);
	return part;
}

} // namespace Libs::Graphics

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_HOST_GPU_RENDERER_MESHDRAWPARTS_H_ */
