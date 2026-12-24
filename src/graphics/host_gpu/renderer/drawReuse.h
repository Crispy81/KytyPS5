#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWREUSE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWREUSE_H_

#include <cstdint>
#include <cstdlib>

// KYTY_DRAW_REUSE=1: a draw takes an image an earlier draw of the same frame acquired without
// repeating the checks and bookkeeping, as long as nothing that could change their outcome
// happened in between, and binds its pipeline only when another one is bound.
namespace Libs::Graphics::DrawReuse {

[[nodiscard]] inline bool Enabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_DRAW_REUSE");
		// The address watch logs every write binding, which reuse would leave out.
		return text != nullptr && *text != '\0' && *text != '0' &&
		       std::getenv("KYTY_WATCH_ADDR") == nullptr;
	}();
	return enabled;
}

struct Outcome {
	uint64_t reused  = 0;
	uint64_t first   = 0; // Not acquired yet this frame.
	uint64_t changed = 0; // The image, its tracking or its description changed.
	uint64_t buffers = 0; // Buffer writes were recorded, maybe over the image.
};

// GPU thread only.
struct Stats {
	Outcome  textures;
	Outcome  colors;
	Outcome  depths;
	uint64_t pipelines_kept  = 0;
	uint64_t pipelines_bound = 0;
};

inline Stats g_stats;

} // namespace Libs::Graphics::DrawReuse

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWREUSE_H_
