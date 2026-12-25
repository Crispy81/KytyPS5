#include "common/freezeTrace.h"

#include "common/debugCounters.h"
#include "common/drawBreakdown.h"
#include "common/hostProfile.h"
#include "common/logging/log.h"
#include "common/textureLoads.h"

#include <array>
#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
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

void LogLate(uint64_t frame_ns, const Totals& now, const Totals& previous, const Usual& usual) {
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
	const bool        long_frame = frame_ns >= LongFrameNs && logged < 200;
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
		LOGF("Freeze:   scopes:%s\n", line.c_str());
	}
	const bool late = frame_ns >= LateFrameNs && usual.frame_ns != 0.0 &&
	                  static_cast<double>(frame_ns) >= usual.frame_ns * 1.4;
	if (late && !long_frame && late_logged < 1500) {
		late_logged++;
		LogLate(frame_ns, now, previous, usual);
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
