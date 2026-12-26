#include "graphics/host_gpu/renderer/occlusionQueries.h"

#include "common/logging/log.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"

#include <algorithm>
#include <cstdlib>
#include <vector>

namespace Libs::Graphics {

// Queries no dump has read yet; past them a draw counts one sample.
constexpr uint32_t QUERY_COUNT = 16384;

OcclusionQueries::OcclusionQueries(GraphicContext& graphics, CommandScheduler& scheduler)
    : m_scheduler(scheduler) {
	if (!graphics.occlusion_queries_enabled) {
		return;
	}
	m_device = graphics.device;
	const vk::QueryPoolCreateInfo info {.queryType  = vk::QueryType::eOcclusion,
	                                    .queryCount = QUERY_COUNT};
	RequireVulkanSuccess(m_device.createQueryPool(&info, nullptr, &m_pool), "vkCreateQueryPool");
	m_device.resetQueryPool(m_pool, 0, QUERY_COUNT);
	m_results.resize(QUERY_COUNT);
	if (graphics.occlusion_query_precise_enabled) {
		m_control = vk::QueryControlFlagBits::ePrecise;
	}
}

OcclusionQueries::~OcclusionQueries() {
	if (m_pool) {
		m_device.destroyQueryPool(m_pool, nullptr);
	}
}

bool OcclusionQueries::DeferEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_OCCLUSION_DEFER");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}

int32_t OcclusionQueries::BeginQuery(const CommandStream& command) {
	if (m_begun - m_read.load(std::memory_order_acquire) == QUERY_COUNT) {
		m_uncounted++;
		return -1;
	}
	const auto query = static_cast<uint32_t>(m_begun++ % QUERY_COUNT);
	command.beginQuery(m_pool, query, m_control);
	return static_cast<int32_t>(query);
}

void OcclusionQueries::Dump(uint64_t address) {
	// Begins dump to the results, ends 8 bytes into them.
	if ((address & 8u) == 0) {
		m_open++;
	} else if (m_open != 0) {
		m_open--;
	}
	m_dumps.push_back({address, m_scheduler.CurrentTick(), m_begun, m_uncounted, address});
}

void OcclusionQueries::PublishDumps() {
	if (m_dumps.back().queries != m_read.load(std::memory_order_acquire)) {
		m_scheduler.Wait(m_dumps.back().tick);
	}
	WriteDumps(m_dumps);
	m_dumps.clear();
}

void OcclusionQueries::WriteDumps(std::span<const PendingDump> dumps) {
	if (dumps.empty()) {
		return;
	}
	auto       next = m_read.load(std::memory_order_relaxed);
	const auto last = dumps.back().queries;
	if (last != next) {
		// The unread queries wrap around the pool at most once.
		for (uint64_t read = next; read < last;) {
			const auto first = static_cast<uint32_t>(read % QUERY_COUNT);
			const auto count =
			    static_cast<uint32_t>(std::min<uint64_t>(last - read, QUERY_COUNT - first));
			// A query can still be unavailable after the wait (NotReady is not an error); it
			// counts as visible (one sample) so the guest does not cull what it measured.
			std::vector<uint64_t> pairs(uint64_t {count} * 2u);
			const auto            result = m_device.getQueryPoolResults(
                m_pool, first, count, pairs.size() * sizeof(uint64_t), pairs.data(),
                2u * sizeof(uint64_t),
                vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWithAvailability);
			if (result != vk::Result::eNotReady) {
				RequireVulkanSuccess(result, "vkGetQueryPoolResults");
			}
			uint32_t unavailable = 0;
			for (uint32_t i = 0; i < count; i++) {
				const bool available    = pairs[2u * i + 1u] != 0;
				m_results[first + i]    = available ? pairs[2u * i] : 1u;
				unavailable            += available ? 0u : 1u;
			}
			if (unavailable != 0 && m_unavailable_logged < 20u) {
				m_unavailable_logged++;
				LOGF("OcclusionQueries: %u of %u query results not ready after the wait; counted as visible\n",
				     unavailable, count);
			}
			m_device.resetQueryPool(m_pool, first, count);
			read += count;
		}
	}
	for (const auto& dump: dumps) {
		for (; next < dump.queries; next++) {
			m_samples += m_results[next % QUERY_COUNT];
		}
		WriteZPassCounters(reinterpret_cast<volatile uint64_t*>(dump.target),
		                   m_samples + dump.uncounted, dump.Begins());
	}
	m_read.store(next, std::memory_order_release);
}

} // namespace Libs::Graphics
