#include "common/freezeTrace.h"

#include "common/debugCounters.h"
#include "common/drawBreakdown.h"
#include "common/hostProfile.h"
#include "common/logging/log.h"
#include "common/textureLoads.h"
#include "common/threadUsage.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>

namespace Common::FreezeTrace {

namespace {

using DebugCounters::Counter;

// How a counter reads in the log.
enum class Unit : uint8_t { Count, Ms, KiB };

struct Item {
	Counter     counter;
	const char* name;
	Unit        unit;
};

constexpr std::array Items {
    Item {Counter::GpuThreadBusyNs, "gpu-thread-busy", Unit::Ms},
    Item {Counter::GpuWaitNs, "gpu-wait", Unit::Ms},
    Item {Counter::GpuWaits, "gpu-waits", Unit::Count},
    Item {Counter::ShaderCompileNs, "shader-compile", Unit::Ms},
    Item {Counter::ShadersCompiled, "shaders", Unit::Count},
    Item {Counter::PipelineCreateNs, "pipeline-create", Unit::Ms},
    Item {Counter::PipelinesCreated, "pipelines", Unit::Count},
    Item {Counter::QueueSubmits, "submits", Unit::Count},
    Item {Counter::Draws, "draws", Unit::Count},
    Item {Counter::Dispatches, "dispatches", Unit::Count},
    Item {Counter::GpuFaults, "faults", Unit::Count},
    Item {Counter::TextureUploadBytes, "texture-upload", Unit::KiB},
    Item {Counter::TextureDownloadBytes, "texture-download", Unit::KiB},
    Item {Counter::BufferUploadBytes, "buffer-upload", Unit::KiB},
    Item {Counter::BufferDownloadBytes, "buffer-download", Unit::KiB},
    Item {Counter::TextureEvictions, "texture-evictions", Unit::Count},
    Item {Counter::BufferEvictions, "buffer-evictions", Unit::Count},
    Item {Counter::GuestFileReadBytes, "file-read", Unit::KiB},
    Item {Counter::StreamReads, "stream-reads", Unit::Count},
    Item {Counter::StreamReadBytes, "stream-read", Unit::KiB},
    Item {Counter::StreamReadNs, "stream-read-time", Unit::Ms},
    Item {Counter::GuestSyncs, "game-syncs", Unit::Count},
    Item {Counter::GuestSyncNs, "game-sync-time", Unit::Ms},
    Item {Counter::GuestUnmaps, "unmaps", Unit::Count},
    Item {Counter::GuestUnmapNs, "unmap-time", Unit::Ms},
    Item {Counter::GuestMapCalls, "map-calls", Unit::Count},
    Item {Counter::GuestMapCallNs, "map-call-time", Unit::Ms},
    Item {Counter::GuestLightMaps, "light-maps", Unit::Count},
    Item {Counter::GuestMapNs, "map-time", Unit::Ms},
    Item {Counter::HostMapNs, "host-map-time", Unit::Ms},
    Item {Counter::GuestFaultNs, "fault-time", Unit::Ms},
    Item {Counter::LogLines, "log-lines", Unit::Count},
    Item {Counter::LogNs, "log-time", Unit::Ms},
};

struct Totals {
	std::array<uint64_t, Items.size()>          counters {};
	std::array<uint64_t, HostProfile::MaxSlots> scope_ns {};
	std::array<uint64_t, HostProfile::MaxSlots> scope_count {};
};

void Read(Totals& totals) {
	for (size_t i = 0; i < Items.size(); i++) {
		totals.counters[i] = DebugCounters::Get(Items[i].counter);
	}
	const auto slots = HostProfile::Detail::g_slot_count.load(std::memory_order_acquire);
	for (size_t i = 0; i < slots; i++) {
		const auto& slot      = HostProfile::Detail::g_slots[i];
		totals.scope_ns[i]    = slot.ns.load(std::memory_order_relaxed);
		totals.scope_count[i] = slot.count.load(std::memory_order_relaxed);
	}
}

// What a usual frame adds: running averages over the frames that were not late.
struct Usual {
	double                                    frame_ns = 0.0;
	std::array<double, Items.size()>          counters {};
	std::array<double, HostProfile::MaxSlots> scope_ns {};
};

// What NoteEvent and NoteWait were told since the last flip.
struct Notes {
	struct Event {
		const char* what   = nullptr;
		uint64_t    ns     = 0;
		uint64_t    bytes  = 0;
		uint64_t    detail = 0;
	};
	struct Wait {
		const char* file       = nullptr;
		uint32_t    line       = 0;
		bool        gpu_thread = false;
		uint64_t    ns         = 0;
		uint32_t    count      = 0;
	};
	std::array<Event, 32> events {};
	std::array<Wait, 24>  waits {};
	uint32_t              event_count = 0; // Those past the end are only counted.
	uint32_t              wait_count  = 0;
};
std::mutex g_notes_mutex;
Notes      g_notes;

std::string Describe(Notes& notes) {
	std::string line;
	char        text[160];
	const auto  waits = std::min<size_t>(notes.wait_count, notes.waits.size());
	std::sort(notes.waits.begin(), notes.waits.begin() + static_cast<std::ptrdiff_t>(waits),
	          [](const auto& a, const auto& b) { return a.ns > b.ns; });
	line += "; card waits:";
	for (size_t i = 0; i < std::min<size_t>(waits, 6); i++) {
		const auto&      wait = notes.waits[i];
		std::string_view file {wait.file};
		if (const auto slash = file.find_last_of("/\\"); slash != std::string_view::npos) {
			file.remove_prefix(slash + 1);
		}
		std::snprintf(text, sizeof(text), " %s%.*s:%u=%.1f/%u", wait.gpu_thread ? "" : "other:",
		              static_cast<int>(file.size()), file.data(), wait.line,
		              static_cast<double>(wait.ns) / 1e6, wait.count);
		line += text;
	}
	line += "; events:";
	for (size_t i = 0; i < std::min<size_t>(notes.event_count, notes.events.size()); i++) {
		const auto& event = notes.events[i];
		std::snprintf(text, sizeof(text), " %s=%.1fms/%" PRIu64 "KiB/%" PRIx64, event.what,
		              static_cast<double>(event.ns) / 1e6, event.bytes >> 10u, event.detail);
		line += text;
	}
	if (notes.event_count > notes.events.size()) {
		line += " and " + std::to_string(notes.event_count - notes.events.size()) + " more";
	}
	return line;
}

void LogLate(uint64_t frame_ns, const Totals& now, const Totals& previous, const Usual& usual,
             Notes& notes, const std::string& threads) {
	std::string line;
	char        text[128];
	for (size_t i = 0; i < Items.size(); i++) {
		const auto added = static_cast<double>(now.counters[i] - previous.counters[i]);
		if (added == 0.0 && usual.counters[i] < 1.0) {
			continue;
		}
		const double unit = Items[i].unit == Unit::Ms ? 1e6 : Items[i].unit == Unit::KiB ? 1024.0 : 1.0;
		std::snprintf(text, sizeof(text), " %s=%.*f(%.*f)", Items[i].name,
		              Items[i].unit == Unit::Ms ? 1 : 0, added / unit,
		              Items[i].unit == Unit::Ms ? 1 : 0, usual.counters[i] / unit);
		line += text;
	}
	line += "; scopes:";
	const auto slots = HostProfile::Detail::g_slot_count.load(std::memory_order_acquire);
	for (size_t i = 0; i < slots; i++) {
		const auto ns = static_cast<double>(now.scope_ns[i] - previous.scope_ns[i]);
		if (ns < usual.scope_ns[i] + 1e6) {
			continue;
		}
		std::snprintf(text, sizeof(text), " %s=%.1f(%.1f)/%" PRIu64,
		              HostProfile::Detail::g_slots[i].name, ns / 1e6, usual.scope_ns[i] / 1e6,
		              now.scope_count[i] - previous.scope_count[i]);
		line += text;
	}
	line += Describe(notes) + threads;
	LOGF("LateFrame: %.1f ms (%.1f):%s\n", static_cast<double>(frame_ns) / 1e6,
	     usual.frame_ns / 1e6, line.c_str());
}

} // namespace

bool Enabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_FREEZE_TRACE");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}

void NoteEvent(const char* what, uint64_t ns, uint64_t bytes, uint64_t detail) {
	if (!Enabled()) {
		return;
	}
	std::scoped_lock lock(g_notes_mutex);
	const auto       index = g_notes.event_count++;
	if (index < g_notes.events.size()) {
		g_notes.events[index] = {what, ns, bytes, detail};
	}
}

void NoteWait(const std::source_location& where, bool gpu_thread, uint64_t ns) {
	if (!Enabled()) {
		return;
	}
	const auto*      file = where.file_name();
	const auto       line = static_cast<uint32_t>(where.line());
	std::scoped_lock lock(g_notes_mutex);
	for (uint32_t i = 0; i < g_notes.wait_count; i++) {
		auto& wait = g_notes.waits[i];
		if (wait.line == line && wait.gpu_thread == gpu_thread && wait.file == file) {
			wait.ns += ns;
			wait.count++;
			return;
		}
	}
	if (g_notes.wait_count < g_notes.waits.size()) {
		g_notes.waits[g_notes.wait_count++] = {file, line, gpu_thread, ns, 1};
	}
}

void OnFlip(uint64_t frame_ns) {
	if (!Enabled()) {
		return;
	}
	static std::mutex mutex;
	static Totals     previous;
	static uint32_t   logged = 0;
	static Usual      usual;
	static uint32_t   late_logged = 0;
	std::scoped_lock  lock(mutex);
	Totals            now;
	Read(now);
	Notes notes;
	{
		std::scoped_lock notes_lock(g_notes_mutex);
		notes = std::exchange(g_notes, {});
	}
	const bool        long_frame = frame_ns >= LongFrameNs && logged < 200;
	const bool        late       = frame_ns >= LateFrameNs && usual.frame_ns != 0.0 &&
	                  static_cast<double>(frame_ns) >= usual.frame_ns * 1.4;
	const auto threads = ThreadUsage::OnFlip(long_frame || late);
	if (long_frame) {
		logged++;
		std::string line;
		char        text[96];
		for (size_t i = 0; i < Items.size(); i++) {
			const auto added = now.counters[i] - previous.counters[i];
			if (added == 0) {
				continue;
			}
			switch (Items[i].unit) {
				case Unit::Count:
					std::snprintf(text, sizeof(text), " %s=%" PRIu64, Items[i].name, added);
					break;
				case Unit::Ms:
					std::snprintf(text, sizeof(text), " %s=%.0fms", Items[i].name,
					              static_cast<double>(added) / 1e6);
					break;
				case Unit::KiB:
					std::snprintf(text, sizeof(text), " %s=%" PRIu64 "KiB", Items[i].name,
					              added >> 10u);
					break;
			}
			line += text;
		}
		LOGF("Freeze: frame of %.0f ms:%s\n", static_cast<double>(frame_ns) / 1e6, line.c_str());
		line.clear();
		const auto slots = HostProfile::Detail::g_slot_count.load(std::memory_order_acquire);
		for (size_t i = 0; i < slots; i++) {
			const auto ns = now.scope_ns[i] - previous.scope_ns[i];
			if (ns < 5'000'000u) {
				continue;
			}
			std::snprintf(text, sizeof(text), " %s=%.0fms/%" PRIu64,
			              HostProfile::Detail::g_slots[i].name, static_cast<double>(ns) / 1e6,
			              now.scope_count[i] - previous.scope_count[i]);
			line += text;
		}
		LOGF("Freeze:   scopes:%s%s%s\n", line.c_str(), Describe(notes).c_str(), threads.c_str());
	}
	if (late && !long_frame && late_logged < 1500) {
		late_logged++;
		LogLate(frame_ns, now, previous, usual, notes, threads);
	}
	// A late frame counts for little, so a slower scene still becomes the usual one.
	const double share = late ? 0.02 : 0.1;
	const auto   blend = [share](double& average, uint64_t added) {
        average += (static_cast<double>(added) - average) * share;
	};
	if (frame_ns != 0 && !long_frame) {
		blend(usual.frame_ns, frame_ns);
		for (size_t i = 0; i < Items.size(); i++) {
			blend(usual.counters[i], now.counters[i] - previous.counters[i]);
		}
		for (size_t i = 0; i < HostProfile::MaxSlots; i++) {
			blend(usual.scope_ns[i], now.scope_ns[i] - previous.scope_ns[i]);
		}
	}
	DrawBreakdown::OnFlip(frame_ns, long_frame);
	TextureLoads::OnFlip(frame_ns, long_frame);
	previous = now;
}

} // namespace Common::FreezeTrace
