#include "graphics/host_gpu/renderer/meshDrawParts.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>

namespace {

using namespace Libs::Graphics;

constexpr MeshLaunchLimits HOST {.groups = 65535, .instances = 65535, .total = 4194304};

TEST(MeshDrawParts, KeepsDrawsWithinTheLimitsWhole) {
	EXPECT_EQ(MeshGroupsPerLaunch(1, 1, HOST), 1u);
	EXPECT_EQ(MeshGroupsPerLaunch(65535, 1, HOST), 65535u);
	EXPECT_EQ(MeshGroupsPerLaunch(65535, 64, HOST), 65535u);
	EXPECT_EQ(MeshGroupsPerLaunch(0, 1, HOST), 0u);
	EXPECT_EQ(MeshGroupsPerLaunch(1, 0, HOST), 0u);
}

TEST(MeshDrawParts, SplitsAtEvenGroupsWithinEveryLimit) {
	// The draw that ended Fallen Order.
	EXPECT_EQ(MeshGroupsPerLaunch(121322, 1, HOST), 65534u);
	// The total binds first.
	const auto groups = MeshGroupsPerLaunch(60000, 1000, HOST);
	EXPECT_EQ(groups, 4194u);
	EXPECT_LE(uint64_t {groups} * 1000u, HOST.total);
	// Too many instances: what one launch can draw.
	const auto instances = MeshInstancesPerLaunch(100000, HOST);
	EXPECT_EQ(instances, 65535u);
	EXPECT_EQ(MeshGroupsPerLaunch(100, instances, HOST), 64u);
	EXPECT_EQ(MeshInstancesPerLaunch(3, HOST), 3u);
	// Never zero, which would not advance.
	const MeshLaunchLimits small {.groups = 1, .instances = 8, .total = 8};
	EXPECT_EQ(MeshGroupsPerLaunch(5, MeshInstancesPerLaunch(9, small), small), 1u);
}

// Every vertex position a whole draw reads is read once by its parts, at the same place.
void ExpectSameVertices(uint32_t index_size, uint32_t step, uint32_t size, uint32_t per_group,
                        uint32_t count) {
	const MeshLaunchLimits limits {.groups = 7, .instances = 4, .total = 14};
	const uint64_t         indices = index_size != 0 ? 0x1'ffff'fffaull : 0; // Carries.
	const MeshDrawData     draw {count, 100u, index_size, static_cast<uint32_t>(indices),
	                         static_cast<uint32_t>(indices >> 32u)};
	const uint32_t         groups = ((count - size) / step + 1u - 1u) / per_group + 1u;
	const uint32_t         part   = MeshGroupsPerLaunch(groups, 2, limits);
	ASSERT_NE(part, 0u);
	uint32_t launched = 0;
	for (uint32_t first = 0; first < groups; first += part) {
		const auto     n    = std::min(part, groups - first);
		const auto     data = MeshDrawFrom(draw, first * per_group * step);
		const uint64_t at   = (uint64_t {data[4]} << 32u) | data[3];
		ASSERT_LE(n * 2u, limits.total);
		EXPECT_EQ(first * per_group % 2u, 0u);
		EXPECT_EQ(data[2], index_size);
		for (uint32_t group = 0; group < n; group++) {
			// As the shader's entry computes them.
			const uint32_t chunk       = group * per_group * step;
			const uint32_t whole_chunk = (first + group) * per_group * step;
			EXPECT_EQ(data[0] - chunk, count - whole_chunk);
			if (index_size != 0) {
				EXPECT_EQ(data[1], 100u);
				EXPECT_EQ(at + uint64_t {chunk} * index_size,
				          indices + uint64_t {whole_chunk} * index_size);
			} else {
				EXPECT_EQ(data[1] + chunk, 100u + whole_chunk);
			}
			launched++;
		}
	}
	EXPECT_EQ(launched, groups);
}

TEST(MeshDrawParts, PartsReadWhatTheWholeDrawReads) {
	ExpectSameVertices(0, 3, 3, 5, 3000);  // Triangle list.
	ExpectSameVertices(2, 3, 3, 5, 3001);  // 16-bit indices.
	ExpectSameVertices(4, 3, 3, 42, 9999); // 32-bit indices.
	ExpectSameVertices(2, 1, 3, 3, 500);   // Strip: neighbouring groups share vertices.
	ExpectSameVertices(0, 1, 1, 1, 1000);  // Points, and fast launch.
}

} // namespace
