#ifndef EMULATOR_SRC_GRAPHICS_PRESENTATION_VIDEORECORDER_H_
#define EMULATOR_SRC_GRAPHICS_PRESENTATION_VIDEORECORDER_H_

#include "common/common.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <cstdint>
#include <memory>

namespace Libs::Graphics {

class CommandScheduler;
struct GraphicContext;
struct VulkanImage;

// Video recording of the game picture: F10 starts and stops it. Every frame the game flips is
// scaled on the GPU, read back and JPEG-encoded on worker threads into a Motion-JPEG .avi
// (plays in VLC, Windows Media Player, browsers), written to KYTY_RECORD_DIR (default
// `_videos`). Each frame is in the file exactly once, so stepping through it frame by frame shows
// what the game drew; the file plays at the average frame rate of the recording. A `.txt` next to
// it lists when each frame was flipped.
//
// KYTY_RECORD_WIDTH  picture width, default 1920 (never larger than the game's), 0 = the game's
// KYTY_RECORD_QUALITY JPEG quality 1-100, default 90
// KYTY_RECORD_AT=<seconds>[,<seconds>...] starts a recording at those times after start-up,
// KYTY_RECORD_SECONDS long (default 10), for runs without a keyboard.

void               VideoRecorderToggle();
void               VideoRecorderStartFromEnvironment();
[[nodiscard]] bool VideoRecorderActive() noexcept;

// Used by the presenter, on its thread, under its lock.
class FrameRecorder final {
public:
	FrameRecorder(GraphicContext& graphics, CommandScheduler& scheduler);
	~FrameRecorder();
	KYTY_CLASS_NO_COPY(FrameRecorder);

	// Starts or finishes a recording as requested and collects finished readbacks.
	void Update();
	// Whether a recording wants frames.
	[[nodiscard]] bool Wanted() const noexcept;
	// Records the copy of `source`, which must be in TRANSFER_SRC_OPTIMAL. Returns the slot to pass
	// to Submitted, or -1 when the frame was dropped.
	[[nodiscard]] int Record(vk::CommandBuffer command, const VulkanImage& source);
	void              Submitted(int slot, uint64_t tick);

private:
	struct Impl;
	std::unique_ptr<Impl> m_impl;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_PRESENTATION_VIDEORECORDER_H_
