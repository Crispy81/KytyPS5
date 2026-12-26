#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWFEATURES_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWFEATURES_H_

#include "common/debugCounters.h"

#include <atomic>
#include <cstdint>
#include <string>

// Savings in the work per draw that can be turned on and off while a game runs, and a test that
// measures what each one saves (F5): the player stands still for up to two minutes while it leaves
// out one after the other, always between two stretches with every one on whose switch is on.
namespace Libs::Graphics::DrawFeatures {

enum Feature : uint32_t {
	// KYTY_LEAN_MEASURE: HostProfile level 2 stops timing every draw and the parts of sampled ones,
	// and slow draws are logged without their steps.
	LeanMeasure = 1u << 0u,
	// KYTY_BIG_TABLE: KYTY_OBTAIN_MEMO remembers 65536 ranges instead of 4096.
	BigTable = 1u << 1u,
	// KYTY_SHADER_MEMOS: KYTY_BUFFER_ONCE and KYTY_BIND_MEMO remember what each shader bound last,
	// not only the last draw.
	ShaderMemos = 1u << 2u,
	// KYTY_SRT_PREFETCH: the tables of the next draws (KYTY_SRT_AHEAD) are fetched into the cache.
	SrtPrefetch = 1u << 3u,
	// KYTY_KEEP_DRAW_STATE: a draw resets only the parts of its state that the last one filled.
	KeepDrawState = 1u << 4u,
	// KYTY_SUBMIT_THREAD: the recording thread (KYTY_RECORD_THREAD) also hands the rendering's
	// command buffers to the driver, and buffer uploads, fills and image clears go through it, so
	// that the GPU thread rarely waits for it.
	SubmitThread = 1u << 5u,
};
inline constexpr uint32_t Count = 6;

inline std::atomic<uint32_t> g_mask {0}; // Written by the GPU thread.

[[nodiscard]] inline bool On(Feature feature) {
	return (g_mask.load(std::memory_order_relaxed) & feature) != 0;
}

// The first draw after a flip. GPU thread.
void OnFrame();

// At the start of every draw, before it uses any feature. GPU thread.
inline void OnDraw() {
	static uint64_t seen  = UINT64_MAX;
	const auto      flips = ::Common::DebugCounters::Get(::Common::DebugCounters::Counter::FlipsRequested);
	if (flips != seen) {
		seen = flips;
		OnFrame();
	}
}

// Starts the test, or stops one that runs. Any thread.
void ToggleTest();
// For the window's title: empty while no test runs. Any thread.
[[nodiscard]] std::string TestStatus();

} // namespace Libs::Graphics::DrawFeatures

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWFEATURES_H_
