#include "graphics/host_gpu/renderer/cache/specGuard.h"

#include "common/assert.h"
#include "common/logging/log.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/helperPass.h"
#include "graphics/host_gpu/renderer/render.h"
#include "gpu_blit_shaders/gpu_spec_guard_spv.h"
#include "graphics/shader/recompiler/ir/passes/SrtWalker.h"
#include "kernel/memory.h"

#include <chrono>
#include <cinttypes>
#include <cstdlib>
#include <cstring>

namespace Libs::Graphics {

namespace {

// An SRT walker load: through the buffer path, so GPU-pending words speculate or wait without a
// page fault; a word outside GPU memory is read directly (a fault there is handled as usual).
uint32_t WalkerLoad(uint64_t address) {
	if (const auto* context = ShaderRecompiler::IR::CurrentSrtWalkContext(); context != nullptr) {
		return context->load(context->userdata, address);
	}
	uint32_t value = 0;
	if (LibKernel::Memory::TryReadWalkerWord(address, &value)) {
		return value;
	}
	if (LibKernel::Memory::TryReadBufferBacking(address, &value, sizeof(value))) {
		return value;
	}
	return *reinterpret_cast<const volatile uint32_t*>(address);
}

const bool g_walker_hook = [] {
	if (SpecGuard::Requested()) {
		ShaderRecompiler::IR::SetSrtWalkerLoadHook(&WalkerLoad);
	}
	return true;
}();

} // namespace

bool SpecGuard::Requested() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_SPEC_SRT");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}

bool SpecGuard::DryRun() {
	static const bool dry = [] {
		const char* text = std::getenv("KYTY_SPEC_SRT");
		return text != nullptr && std::strcmp(text, "2") == 0;
	}();
	return dry;
}

bool SpecGuard::Unguarded() {
	static const bool unguarded = [] {
		const char* text = std::getenv("KYTY_SPEC_SRT");
		return text != nullptr && std::strcmp(text, "3") == 0;
	}();
	return unguarded;
}

SpecGuard::SpecGuard(GraphicContext& graphics, CommandScheduler& scheduler)
    : m_graphics(graphics), m_scheduler(scheduler) {
	m_predicates = std::make_unique<Buffer>(
	    graphics, scheduler, MemoryUsage::Download, 0,
	    vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst |
	        vk::BufferUsageFlagBits::eConditionalRenderingEXT,
	    uint64_t {Slots} * sizeof(uint32_t));

	vk::DescriptorSetLayoutBinding bindings[2] {};
	for (uint32_t i = 0; i < 2; i++) {
		bindings[i].binding         = i;
		bindings[i].descriptorType  = vk::DescriptorType::eStorageBuffer;
		bindings[i].descriptorCount = 1;
		bindings[i].stageFlags      = vk::ShaderStageFlagBits::eCompute;
	}
	vk::DescriptorSetLayoutCreateInfo layout_info {};
	layout_info.flags        = HelperSetFlags();
	layout_info.bindingCount = 2;
	layout_info.pBindings    = bindings;
	RequireVulkanSuccess(graphics.device.createDescriptorSetLayout(&layout_info, nullptr, &m_layout),
	                     "create speculation-guard descriptor layout");
	vk::PushConstantRange push {};
	push.stageFlags = vk::ShaderStageFlagBits::eCompute;
	push.size       = sizeof(uint32_t);
	vk::PipelineLayoutCreateInfo pipeline_layout_info {};
	pipeline_layout_info.setLayoutCount         = 1;
	pipeline_layout_info.pSetLayouts            = &m_layout;
	pipeline_layout_info.pushConstantRangeCount = 1;
	pipeline_layout_info.pPushConstantRanges    = &push;
	RequireVulkanSuccess(
	    graphics.device.createPipelineLayout(&pipeline_layout_info, nullptr, &m_pipeline_layout),
	    "create speculation-guard pipeline layout");
	m_pipeline = CreateComputePipeline(graphics.device, GPU_SPEC_GUARD_SPV, m_pipeline_layout,
	                                   "create speculation-guard pipeline");
}

SpecGuard::~SpecGuard() {
	m_graphics.device.destroyPipeline(m_pipeline, nullptr);
	m_graphics.device.destroyPipelineLayout(m_pipeline_layout, nullptr);
	m_graphics.device.destroyDescriptorSetLayout(m_layout, nullptr);
}

bool SpecGuard::TrySpeculate(uint64_t vaddr, uint64_t device_address, uint32_t value) {
	auto& stat = m_stats[vaddr];
	if (stat.stable < StableNeeded || m_scheduler.CurrentTick() < stat.banned_until ||
	    m_entries.size() >= 4096 || m_banned.contains(vaddr)) {
		return false;
	}
	m_speculated++;
	if (DryRun() || Unguarded()) {
		return true;
	}
	m_entries.push_back({device_address, value, 0});
	m_addresses.push_back(vaddr);
	return true;
}

void SpecGuard::Learn(uint64_t vaddr, bool unchanged) {
	if (m_stats.size() > (1u << 20u)) {
		m_stats.clear();
	}
	auto& stat  = m_stats[vaddr];
	stat.stable = unchanged ? stat.stable + 1 : 0;
}

void SpecGuard::Ban(uint64_t vaddr) {
	m_banned.insert(vaddr);
	m_stats[vaddr].stable = 0;
}

void SpecGuard::EmitGuard(CommandBuffer& buffer, StreamBuffer& stream) {
	if (m_entries.empty()) {
		return;
	}
	m_slot = m_next_slot;
	m_next_slot = (m_next_slot + 1) % Slots;
	for (auto& entry: m_entries) {
		entry.slot = m_slot;
	}
	// First: the copy can submit the command buffer when its ring is full.
	const auto bytes = m_entries.size() * sizeof(Entry);
	const auto offset =
	    stream.Copy(m_entries.data(), bytes,
	                m_graphics.physical_device_properties.limits.minStorageBufferOffsetAlignment);
	buffer.EndRendering();
	const auto command = buffer.Handle();
	command.fillBuffer(m_predicates->Handle(), uint64_t {m_slot} * sizeof(uint32_t),
	                   sizeof(uint32_t), 1u);
	// The writers of the speculated words, and the predicate fill, come before the comparison.
	vk::MemoryBarrier2 before {};
	before.srcStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
	before.srcAccessMask = vk::AccessFlagBits2::eMemoryWrite;
	before.dstStageMask  = vk::PipelineStageFlagBits2::eComputeShader;
	before.dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite;
	vk::DependencyInfo dependency {};
	dependency.memoryBarrierCount = 1;
	dependency.pMemoryBarriers    = &before;
	command.pipelineBarrier2(dependency);

	const vk::DescriptorBufferInfo infos[] {
	    {stream.Handle(), offset, bytes},
	    {m_predicates->Handle(), 0, m_predicates->Size()},
	};
	vk::WriteDescriptorSet writes[2] {};
	for (uint32_t i = 0; i < 2; i++) {
		writes[i].dstBinding      = i;
		writes[i].descriptorCount = 1;
		writes[i].descriptorType  = vk::DescriptorType::eStorageBuffer;
		writes[i].pBufferInfo     = &infos[i];
	}
	command.bindPipeline(vk::PipelineBindPoint::eCompute, m_pipeline);
	SetHelperDescriptors(m_scheduler, command, vk::PipelineBindPoint::eCompute, m_layout,
	                     m_pipeline_layout, 2, writes);
	const auto count = static_cast<uint32_t>(m_entries.size());
	command.pushConstants(m_pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0,
	                      sizeof(count), &count);
	m_scheduler.MarkGpuWork("host-guard", count);
	command.dispatch((count + 63u) / 64u, 1, 1);

	vk::MemoryBarrier2 after {};
	after.srcStageMask  = vk::PipelineStageFlagBits2::eComputeShader;
	after.srcAccessMask = vk::AccessFlagBits2::eShaderWrite;
	after.dstStageMask  = vk::PipelineStageFlagBits2::eConditionalRenderingEXT |
	                     vk::PipelineStageFlagBits2::eHost;
	after.dstAccessMask = vk::AccessFlagBits2::eConditionalRenderingReadEXT |
	                      vk::AccessFlagBits2::eHostRead;
	dependency.pMemoryBarriers = &after;
	command.pipelineBarrier2(dependency);

	m_pending.push_back({m_scheduler.CurrentTick(), m_slot, m_addresses});
	m_guards++;
	m_condition = true;
}

void SpecGuard::BeginCondition(const CommandStream& command) {
	if (!m_condition) {
		return;
	}
	vk::ConditionalRenderingBeginInfoEXT info {};
	info.buffer = m_predicates->Handle();
	info.offset = uint64_t {m_slot} * sizeof(uint32_t);
	command.beginConditionalRenderingEXT(info);
}

void SpecGuard::EndCondition(const CommandStream& command) {
	if (!m_condition) {
		return;
	}
	command.endConditionalRenderingEXT();
	m_condition = false;
	BeginWork();
}

void SpecGuard::Poll() {
	while (!m_pending.empty() && m_scheduler.IsFree(m_pending.front().tick)) {
		const auto& pending = m_pending.front();
		const auto  offset  = uint64_t {pending.slot} * sizeof(uint32_t);
		m_predicates->Invalidate(offset, sizeof(uint32_t));
		uint32_t value = 1;
		std::memcpy(&value, m_predicates->Mapped().data() + offset, sizeof(value));
		if (value == 0) {
			m_skips++;
			const auto until = m_scheduler.CurrentTick() + BanTicks;
			for (const auto address: pending.addresses) {
				auto& stat        = m_stats[address];
				stat.stable       = 0;
				stat.banned_until = until;
			}
		}
		m_pending.pop_front();
	}
	static auto last = std::chrono::steady_clock::now();
	const auto  now  = std::chrono::steady_clock::now();
	if (now - last >= std::chrono::seconds(5)) {
		const double seconds = std::chrono::duration<double>(now - last).count();
		LOGF("SpecGuard: %.0f speculated reads/s, %.0f guarded draws/s, %.1f skipped draws/s, "
		     "dry run %.0f/s right %.1f/s wrong\n",
		     static_cast<double>(m_speculated) / seconds, static_cast<double>(m_guards) / seconds,
		     static_cast<double>(m_skips) / seconds, static_cast<double>(m_dry_hits) / seconds,
		     static_cast<double>(m_dry_misses) / seconds);
		m_speculated = m_guards = m_skips = m_dry_hits = m_dry_misses = 0;
		last = now;
	}
}

} // namespace Libs::Graphics
