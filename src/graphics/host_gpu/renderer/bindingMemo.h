#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BINDINGMEMO_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BINDINGMEMO_H_

#include <cstdint>
#include <cstdlib>

// Work a draw or dispatch leaves out because the one before it did the same. Each switch: 0 (the
// default) off, 1 on, 2 also does the work and counts different results as wrong.
namespace Libs::Graphics {
class Buffer;
}

namespace Libs::Graphics::BindingMemo {

[[nodiscard]] inline int Level(const char* name) {
	const char* text = std::getenv(name);
	return text == nullptr || *text == '\0' || *text == '0' ? 0 : *text == '2' ? 2 : 1;
}

// KYTY_BUFFER_ONCE: a shader's buffer is found once per draw instead of twice, and the binding of
// a buffer that is only read is kept while its descriptor and everything ObtainBuffer's own memo
// (KYTY_OBTAIN_MEMO 1, 3 or 5, which it needs) depends on are the same.
[[nodiscard]] inline int BufferLevel() {
	static const int level = Level("KYTY_BUFFER_ONCE");
	return level;
}

// KYTY_BIND_MEMO: samplers and texture views are kept while their descriptors and images are the
// same, and an image already in the state it is wanted in is left alone.
[[nodiscard]] inline int BindLevel() {
	static const int level = Level("KYTY_BIND_MEMO");
	return level;
}

// KYTY_MATCH_MEMO: resource tables prepared by other threads (KYTY_SRT_AHEAD) come with a hash of
// what selects the shader's variant, so a variant found before needs no comparison.
[[nodiscard]] inline int MatchLevel() {
	static const int level = Level("KYTY_MATCH_MEMO");
	return level;
}

// GPU thread.
struct Stats {
	uint64_t ranges_kept      = 0; // Address and size, from the descriptor.
	uint64_t ranges_full      = 0;
	uint64_t finds_kept       = 0; // Whether a host buffer holds the range.
	uint64_t finds_full       = 0;
	uint64_t buffers_kept     = 0; // The whole binding.
	uint64_t buffers_full     = 0;
	uint64_t copied_again     = 0; // Level 2: both answers are copies of the same bytes.
	uint64_t buffers_wrong    = 0;
	uint64_t views_kept       = 0;
	uint64_t views_full       = 0;
	uint64_t samplers_kept    = 0;
	uint64_t samplers_full    = 0;
	uint64_t binds_wrong      = 0;
	uint64_t matches_kept     = 0;
	uint64_t matches_full     = 0;
	uint64_t matches_unmarked = 0; // Tables this thread prepared itself.
	uint64_t matches_wrong    = 0;
};
inline Stats g_stats;

// What an answer of BufferCache::ObtainBuffer holds in, besides what RepeatRead checks.
struct ReadStamp {
	uint64_t window        = 0;
	uint64_t guest_epoch   = 0;
	uint64_t tick          = 0;
	uint64_t buffers       = 0;
	uint64_t registrations = 0;
	bool     usable        = false;
	bool     operator==(const ReadStamp&) const = default;
};

struct ReadAnswer {
	Buffer*  buffer   = nullptr; // Null: the next read must ask again.
	bool     copy     = false;   // In the stream buffer.
	uint64_t position = 0;
	uint64_t writes   = 0;
};

} // namespace Libs::Graphics::BindingMemo

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BINDINGMEMO_H_
