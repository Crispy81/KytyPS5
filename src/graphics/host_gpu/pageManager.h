#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_PAGEMANAGER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_PAGEMANAGER_H_

#include "common/common.h"
#include "graphics/host_gpu/regionDefinitions.h"

#include <memory>

namespace Libs::Graphics {

enum class PageFaultAccess { Read, Write, Execute };

// KYTY_PAGE_HISTORY: told about every page watch change while set.
inline void (*g_page_watch_note)(const char* what, uint64_t vaddr, uint64_t size) noexcept = nullptr;

// KYTY_HOST_PROFILE: host protection calls the thread made, for callers that split their own time.
struct ProtectCalls {
	uint64_t ns    = 0;
	uint64_t calls = 0;
	uint64_t bytes = 0;
};
inline thread_local ProtectCalls t_protect_calls;

class PageManager final {
public:
	PageManager();
	// The owner must stop all PageManager callers before destruction.
	~PageManager();

	KYTY_CLASS_NO_COPY(PageManager);

	template <bool track, bool is_read = false>
	void UpdatePageWatchers(uint64_t vaddr, uint64_t size);
	template <bool track, bool is_read = false>
	void UpdatePageWatchersForRegion(uint64_t base_addr, RegionBits& mask);

	// Grants read/write access to one tracked page until ClosePage, whatever its watchers ask.
	// Watcher changes in between take effect at ClosePage. Returns false for an untracked page.
	bool OpenPage(uint64_t page_addr);
	void ClosePage(uint64_t page_addr);
	// Puts the watchers' protection back over tracked pages in the range after something else
	// (a guest mprotect) set the host protection there. Returns the bytes protected again.
	uint64_t Rewatch(uint64_t vaddr, uint64_t size);

private:
	struct Impl;
	std::unique_ptr<Impl> m_impl;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_PAGEMANAGER_H_
