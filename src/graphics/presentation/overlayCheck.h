#ifndef EMULATOR_SRC_GRAPHICS_PRESENTATION_OVERLAYCHECK_H_
#define EMULATOR_SRC_GRAPHICS_PRESENTATION_OVERLAYCHECK_H_

#include "common/common.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <cstdint>
#include <initializer_list>
#include <string>

namespace Libs::Graphics {

class CommandScheduler;

// KYTY_OVERLAY_CHECK=1: after the startup image appears and after F2 or F3 shows a panel, reads
// back the window's picture just before and just after the overlay is drawn. The log then says
// where the overlay should be and where the picture changed, and a small copy of the picture goes
// to `_capture/overlay_*.bmp` (10-bit HDR pictures look pale there). Costs nothing in between.

// What the overlay was asked to draw, in window pixels.
struct OverlayDrawSummary {
	uint32_t lists    = 0;
	uint32_t commands = 0;
	uint32_t vertices = 0;
	bool     own_positions = false; // Clip-space vertices instead of ImGui's push constants.
	float    left   = 0.0f;
	float    top    = 0.0f;
	float    right  = 0.0f;
	float    bottom = 0.0f;
};

// Checks the picture these many milliseconds from now, instead of any earlier request with the
// same reason. Any thread.
void RequestOverlayCheck(const char* reason, std::initializer_list<int> delays_ms);

// Used by the swapchain, on the present thread.
class OverlayCheck final {
public:
	explicit OverlayCheck(GraphicContext& graphics): m_graphics(graphics) {}
	~OverlayCheck();
	KYTY_CLASS_NO_COPY(OverlayCheck);

	[[nodiscard]] static bool Enabled();

	void SetReadable(bool readable) { m_readable = readable; }
	// Whether this frame is to be checked. `drawn`: the frame has an overlay.
	[[nodiscard]] bool Take(bool drawn);
	// Copies the picture, a color attachment outside a render pass, and leaves it one.
	void Copy(vk::CommandBuffer command, vk::Image image, vk::Extent2D extent, vk::Format format,
	          bool after);
	void Describe(const OverlayDrawSummary& summary) { m_summary = summary; }
	void Submitted(uint64_t tick);
	// Reports a finished check.
	void Collect(CommandScheduler& scheduler);
	// The queue is idle and the swapchain goes away.
	void Release();

private:
	enum class State : uint8_t { Idle, Taken, Recorded, Submitted };

	[[nodiscard]] bool Allocate(vk::DeviceSize size);
	void               Free();
	void               Report() const;
	void               WritePicture(const uint32_t* pixels) const;

	GraphicContext&    m_graphics;
	VkBuffer           m_buffer     = VK_NULL_HANDLE;
	VmaAllocation      m_allocation = nullptr;
	const void*        m_mapped     = nullptr;
	vk::DeviceSize     m_size       = 0;
	bool               m_readable   = false;
	State              m_state      = State::Idle;
	uint64_t           m_tick       = 0;
	uint32_t           m_number     = 0;
	uint32_t           m_step       = 1;
	uint32_t           m_rows       = 0;
	std::string        m_reason;
	vk::Extent2D       m_extent {};
	vk::Format         m_format = vk::Format::eUndefined;
	OverlayDrawSummary m_summary;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_PRESENTATION_OVERLAYCHECK_H_
