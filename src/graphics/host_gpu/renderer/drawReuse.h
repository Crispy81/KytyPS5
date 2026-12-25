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

// KYTY_OBTAIN_MEMO=1: a range a shader or draw reads again takes the host buffer found the first
// time, without asking the memory trackers again, while nothing could change the answer: the same
// draw window (no packet in between that waits, writes or dispatches), the same submission of the
// guest and of the host, and no guest buffer made or removed. Ranges that shaders write, typed
// buffers and ranges an image could supply (64 KiB and more) always take the full path.
// 2: also takes the full path every time and counts different answers.
// 3: as 1, and typed buffers and large ranges are remembered too when no image lies over them, until
// an image is registered anywhere. 4: 3 with the check of 2.
// 5: as 3, and an answer that names a guest buffer also holds in later draw windows and
// submissions while the CPU has written nothing in the range since it was uploaded. 6: 5 with the
// check of 2.
[[nodiscard]] inline int ObtainMemoLevel() {
	static const int level = [] {
		const char* text = std::getenv("KYTY_OBTAIN_MEMO");
		// The address watch logs every read.
		if (text == nullptr || *text == '\0' || *text == '0' ||
		    std::getenv("KYTY_WATCH_ADDR") != nullptr) {
			return 0;
		}
		return *text >= '2' && *text <= '6' ? *text - '0' : 1;
	}();
	return level;
}

// KYTY_BIND_REUSE=1: vertex and index buffers are bound only when they differ from those bound in
// the command buffer, and shader constants equal to the last ones uploaded are not uploaded again.
[[nodiscard]] inline bool BindReuseEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_BIND_REUSE");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}

struct ObtainStats {
	uint64_t reused  = 0;
	uint64_t fresh   = 0; // Not looked up yet, or its place was taken.
	uint64_t window  = 0; // A packet that may change memory came in between.
	uint64_t submit  = 0; // The command buffer was submitted.
	uint64_t buffers = 0; // A buffer was made, removed or written.
	uint64_t written = 0; // Never remembered: written by the shader.
	uint64_t images  = 0; // Never remembered: an image may supply the bytes.
	uint64_t reused_images = 0; // Of reused: typed or large, no image over the range. Level 3.
	uint64_t reused_later  = 0; // Of reused: from an earlier window or submission. Level 5.
	uint64_t wrong   = 0; // Levels 2, 4 and 6.
};

struct BindStats {
	uint64_t vertex_kept   = 0;
	uint64_t vertex_bound  = 0;
	uint64_t index_kept    = 0;
	uint64_t index_bound   = 0;
	uint64_t uploads_kept  = 0;
	uint64_t uploads       = 0;
};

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

inline Stats       g_stats;
inline ObtainStats g_obtain;
inline BindStats   g_binds;

} // namespace Libs::Graphics::DrawReuse

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWREUSE_H_
