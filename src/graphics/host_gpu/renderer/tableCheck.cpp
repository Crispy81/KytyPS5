#include "graphics/host_gpu/renderer/tableCheck.h"

#include "common/assert.h"
#include "common/logging/log.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"

#include <algorithm>
#include <cinttypes>
#include <cstdlib>
#include <mutex>
#include <vector>

namespace Libs::Graphics {
namespace {

struct Declared {
	uint32_t           binding = 0;
	vk::DescriptorType type {};
	uint32_t           count = 0;
};

std::mutex                                                         g_mutex;
std::unordered_map<vk::DescriptorSetLayout, std::vector<Declared>> g_layouts;

template <typename Native, typename Handle>
uint64_t Number(Handle handle) {
	return reinterpret_cast<uint64_t>(static_cast<Native>(handle));
}

// Descriptors without a resource, which the shader may still select.
uint32_t CountNull(const vk::WriteDescriptorSet& write) {
	uint32_t count = 0;
	for (uint32_t i = 0; i < write.descriptorCount; i++) {
		if (write.descriptorType == vk::DescriptorType::eStorageBuffer) {
			count += write.pBufferInfo == nullptr || !write.pBufferInfo[i].buffer ? 1u : 0u;
		} else if (write.pImageInfo == nullptr) {
			count++;
		} else if (write.descriptorType == vk::DescriptorType::eSampler) {
			count += !write.pImageInfo[i].sampler ? 1u : 0u;
		} else {
			count += !write.pImageInfo[i].imageView ? 1u : 0u;
		}
	}
	return count;
}

std::string Describe(std::span<const vk::WriteDescriptorSet> writes) {
	std::string text;
	for (const auto& write: writes) {
		text += fmt::sprintf(" %u:%s*%u", write.dstBinding, vk::to_string(write.descriptorType),
		                     write.descriptorCount);
		if (const auto null = CountNull(write); null != 0) text += fmt::sprintf("(null=%u)", null);
	}
	return text;
}

} // namespace

bool TableCheck::Enabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_TABLE_CHECK");
		return text == nullptr || *text != '0';
	}();
	return enabled;
}

void TableCheck::NoteLayout(vk::DescriptorSetLayout                         layout,
                            std::span<const vk::DescriptorSetLayoutBinding> bindings) {
	if (!Enabled()) return;
	std::vector<Declared> declared;
	declared.reserve(bindings.size());
	for (const auto& binding: bindings) {
		declared.push_back({binding.binding, binding.descriptorType, binding.descriptorCount});
	}
	std::scoped_lock lock(g_mutex);
	g_layouts[layout] = std::move(declared);
}

void TableCheck::ForgetLayout(vk::DescriptorSetLayout layout) {
	if (!Enabled()) return;
	std::scoped_lock lock(g_mutex);
	g_layouts.erase(layout);
}

void TableCheck::Compare(vk::DescriptorSetLayout                 layout,
                         std::span<const vk::WriteDescriptorSet> writes) const {
	std::scoped_lock lock(g_mutex);
	const auto       found = g_layouts.find(layout);
	if (found == g_layouts.end()) return; // Not one of the pipeline cache's.
	const auto& declared = found->second;
	const bool  same     = declared.size() == writes.size() &&
	                  std::ranges::all_of(writes, [&](const vk::WriteDescriptorSet& write) {
		                  return std::ranges::any_of(declared, [&](const Declared& binding) {
			                  return binding.binding == write.dstBinding &&
			                         binding.type == write.descriptorType &&
			                         binding.count == write.descriptorCount;
		                  });
	                  });
	if (same) return;
	std::string expected;
	for (const auto& binding: declared) {
		expected += fmt::sprintf(" %u:%s*%u", binding.binding, vk::to_string(binding.type),
		                         binding.count);
	}
	EXIT("TableCheck: the descriptors do not match the pipeline's layout, shader=0x%016" PRIx64
	     " secondary=0x%016" PRIx64 "\nlayout:%s\nwritten:%s\n",
	     m_shader, m_secondary, expected, Describe(writes));
}

void TableCheck::Set(CommandScheduler& scheduler, vk::DescriptorSet set,
                     vk::DescriptorSetLayout layout, vk::PipelineBindPoint point,
                     std::span<const vk::WriteDescriptorSet> writes) {
	if (!Enabled()) return;
	const auto tick = scheduler.CurrentTick();
	if (!set) {
		EXIT("TableCheck: a null descriptor set, shader=0x%016" PRIx64 " secondary=0x%016" PRIx64
		     " tick=%" PRIu64 "\n",
		     m_shader, m_secondary, tick);
	}
	const auto [used, is_new] = m_set_ticks.try_emplace(set, tick);
	if (!is_new) {
		if (!scheduler.IsFree(used->second)) {
			EXIT("TableCheck: descriptor set 0x%" PRIx64 " of tick %" PRIu64
			     " is handed out again at tick %" PRIu64 " while in use, shader=0x%016" PRIx64
			     " secondary=0x%016" PRIx64 "\n",
			     Number<VkDescriptorSet>(set), used->second, tick, m_shader, m_secondary);
		}
		used->second = tick;
	}
	Compare(layout, writes);
	if (m_layouts.try_emplace(layout, true).second) {
		LOGF("TableFirst: tick=%" PRIu64 " %s shader=0x%016" PRIx64 " secondary=0x%016" PRIx64
		     " layout=0x%" PRIx64 " set=0x%" PRIx64 "%s\n",
		     tick, point == vk::PipelineBindPoint::eCompute ? "dispatch" : "draw", m_shader,
		     m_secondary, Number<VkDescriptorSetLayout>(layout), Number<VkDescriptorSet>(set),
		     Describe(writes));
	}
}

void TableCheck::Pushed(vk::DescriptorSetLayout                 layout,
                        std::span<const vk::WriteDescriptorSet> writes) {
	if (!Enabled() || !m_layouts.try_emplace(layout, true).second) return;
	Compare(layout, writes);
}

void TableCheck::None(vk::DescriptorSetLayout layout) {
	if (!Enabled() || !m_layouts.try_emplace(layout, true).second) return;
	Compare(layout, {});
}

void TableCheck::Bound(CommandScheduler& scheduler, vk::CommandBuffer command,
                       vk::Pipeline pipeline) {
	m_tick     = scheduler.CurrentTick();
	m_command  = command;
	m_pipeline = pipeline;
}

void TableCheck::Work(CommandScheduler& scheduler, vk::CommandBuffer command,
                      vk::Pipeline pipeline, const char* kind) const {
	if (!Enabled()) return;
	const auto tick    = scheduler.CurrentTick();
	const auto current = scheduler.Current().Stream().Target();
	if (m_tick == tick && m_command == current && command == current && m_pipeline == pipeline) {
		return;
	}
	EXIT("TableCheck: %s with its descriptors in another command buffer, shader=0x%016" PRIx64
	     " secondary=0x%016" PRIx64 "\ndescriptors: tick=%" PRIu64 " command=0x%" PRIx64
	     " pipeline=0x%" PRIx64 "\nwork: tick=%" PRIu64 " command=0x%" PRIx64
	     " pipeline=0x%" PRIx64 "\ncurrent command=0x%" PRIx64 "\n",
	     kind, m_shader, m_secondary, m_tick, Number<VkCommandBuffer>(m_command),
	     Number<VkPipeline>(m_pipeline), tick, Number<VkCommandBuffer>(command),
	     Number<VkPipeline>(pipeline), Number<VkCommandBuffer>(current));
}

} // namespace Libs::Graphics
