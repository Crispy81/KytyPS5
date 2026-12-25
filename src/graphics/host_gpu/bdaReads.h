#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_BDAREADS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_BDAREADS_H_

#include "graphics/host_gpu/rangeSet.h"
#include "graphics/host_gpu/renderer/cache/multiLevelPageTable.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace Libs::Graphics {

// Which pages of guest buffers shaders read through raw addresses. A watched page's entry in the
// shaders' page table is tagged, which makes them report the first read. A page that goes unread
// long enough can be left out of the uploads made before such shaders; its entry then points at the
// guest's own bytes, still tagged, so a first read finds the data and brings the page back.
// Not synchronized: the GPU thread owns it. Pages are guest page numbers.
class BdaReads final {
public:
	static constexpr uint32_t ObserveFrames = 120;  // Unread this long before a page is left out.
	static constexpr uint32_t HoldFrames    = 3000; // Read or held pages are watched again after.

	enum class State : uint8_t {
		None,    // No buffer owns the page.
		Watched, // Uploaded; reads are reported.
		Read,    // Uploaded; read since it was watched.
		Kept,    // Uploaded; not left out for a while, or ever.
		Skipped, // Left out; reads are reported and served from guest memory.
	};
	enum class Use { Unowned, Watching, Unread, Read, Kept, Skipped };

	// Whether the table entry of a page in this state reports reads.
	[[nodiscard]] static bool Tagged(State state) {
		return state == State::Watched || state == State::Skipped;
	}

	// A buffer took over the pages; the caller writes their tagged entries.
	void Own(uint64_t first, uint64_t last, uint32_t frame) {
		for (auto page = first; page < last && page < Table::kPageCount; ++page) {
			auto& entry = m_pages[page];
			entry       = {frame, entry.forever ? State::Kept : State::Watched, entry.forever};
		}
		Forget(first, last);
	}
	// The pages lost their buffer.
	void Disown(uint64_t first, uint64_t last) {
		for (auto page = first; page < last && page < Table::kPageCount; ++page) {
			if (auto* entry = m_pages.Find(page); entry != nullptr) {
				entry->state = State::None;
			}
		}
		Forget(first, last);
	}

	// A shader reported the page. False when no buffer owns it. `resume(page)` runs for a page that
	// was left out: its written bytes have to be uploaded again.
	template <typename Resume>
	bool NoteRead(uint64_t page, uint32_t frame, Resume&& resume) {
		auto* entry = Owned(page);
		if (entry == nullptr) {
			return false;
		}
		// Reports arrive frames late; a page kept meanwhile stays kept.
		if (entry->state == State::Watched || entry->state == State::Skipped) {
			Change(page, *entry, State::Read, frame, resume);
		}
		return true;
	}
	// The pages stay uploaded for a while, or `forever`: also under a later buffer.
	template <typename Resume>
	void Keep(uint64_t first, uint64_t last, uint32_t frame, bool forever, Resume&& resume) {
		for (auto page = first; page < last; ++page) {
			if (auto* entry = Owned(page); entry != nullptr) {
				entry->forever = entry->forever || forever;
				Change(page, *entry, State::Kept, frame, resume);
			}
		}
	}
	// Guest memory stops being the pages' newest data, or goes away: left-out pages come back.
	template <typename Resume>
	void Release(uint64_t first, uint64_t last, uint32_t frame, Resume&& resume) {
		if (first >= last || m_skipped.Empty() || !m_skipped.Intersects(first, last - first)) {
			return;
		}
		std::vector<uint64_t> pages;
		m_skipped.ForEachInRange(first, last - first, [&](uint64_t begin, uint64_t end) {
			for (auto page = begin; page < end; ++page) {
				pages.push_back(page);
			}
		});
		for (const auto page: pages) {
			Change(page, *Owned(page), State::Watched, frame, resume);
		}
	}

	// How the page counts for an upload in this frame. Starts watching again after a long hold.
	[[nodiscard]] Use Check(uint64_t page, uint32_t frame) {
		auto* entry = Owned(page);
		if (entry == nullptr) {
			return Use::Unowned;
		}
		const auto age = frame - entry->frame;
		switch (entry->state) {
			case State::Skipped: return Use::Skipped;
			case State::Watched: return age >= ObserveFrames ? Use::Unread : Use::Watching;
			default: break;
		}
		if (age >= HoldFrames && !entry->forever) {
			Change(page, *entry, State::Watched, frame, [](uint64_t) {});
			return Use::Watching;
		}
		return entry->state == State::Read ? Use::Read : Use::Kept;
	}
	// Leaves out a page Check found unread.
	void Skip(uint64_t page, uint32_t frame) {
		if (auto* entry = Owned(page); entry != nullptr && entry->state == State::Watched) {
			Change(page, *entry, State::Skipped, frame, [](uint64_t) {});
		}
	}

	[[nodiscard]] State StateOf(uint64_t page) const {
		const auto* entry = page < Table::kPageCount ? m_pages.Find(page) : nullptr;
		return entry == nullptr ? State::None : entry->state;
	}
	[[nodiscard]] size_t SkippedCount() const { return m_skipped_count; }
	[[nodiscard]] bool   AnySkipped(uint64_t first, uint64_t last) const {
		return first < last && !m_skipped.Empty() && m_skipped.Intersects(first, last - first);
	}
	[[nodiscard]] bool   HasChanges() const { return !m_changed.empty(); }
	// Pages whose table entry may have to change since the last call, ascending, each once.
	[[nodiscard]] std::vector<uint64_t> TakeChanged() {
		std::ranges::sort(m_changed);
		const auto rest = std::ranges::unique(m_changed);
		m_changed.erase(rest.begin(), rest.end());
		return std::exchange(m_changed, {});
	}

private:
	struct Page {
		uint32_t frame;   // When it entered the state; for a kept page, last kept.
		State    state;   // Zero: none.
		bool     forever; // Never left out.
	};
	using Table = MultiLevelPageTable<Page, 14, 44, 20>;

	[[nodiscard]] Page* Owned(uint64_t page) {
		auto* entry = page < Table::kPageCount ? m_pages.Find(page) : nullptr;
		return entry == nullptr || entry->state == State::None ? nullptr : entry;
	}
	template <typename Resume>
	void Change(uint64_t page, Page& entry, State state, uint32_t frame, Resume&& resume) {
		const auto before = entry.state;
		entry.frame       = frame;
		entry.state       = state;
		if (before == state) {
			return;
		}
		if (Tagged(before) != Tagged(state) || before == State::Skipped || state == State::Skipped) {
			m_changed.push_back(page);
		}
		if (state == State::Skipped) {
			m_skipped.Add(page, 1);
			m_skipped_count++;
		} else if (before == State::Skipped) {
			m_skipped.Subtract(page, 1);
			m_skipped_count--;
			resume(page);
		}
	}
	void Forget(uint64_t first, uint64_t last) {
		if (first >= last || m_skipped.Empty()) {
			return;
		}
		m_skipped.ForEachInRange(first, last - first, [this](uint64_t begin, uint64_t end) {
			m_skipped_count -= static_cast<size_t>(end - begin);
		});
		m_skipped.Subtract(first, last - first);
	}

	Table                 m_pages;
	RangeSet              m_skipped; // Of page numbers.
	size_t                m_skipped_count = 0;
	std::vector<uint64_t> m_changed;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_BDAREADS_H_
