#include "graphics/presentation/overlayCheck.h"

#include "common/logging/log.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <system_error>
#include <utility>
#include <vector>

namespace Libs::Graphics {

namespace {

using Clock = std::chrono::steady_clock;

// One picture row in every few is read: enough to place a panel, and a few MB at most.
constexpr uint32_t MAX_ROWS = 270;

struct Request {
	std::string       reason;
	Clock::time_point at;
};

std::mutex           g_mutex;
std::vector<Request> g_requests;
std::atomic<size_t>  g_request_count {0};

void Add(std::string reason, Clock::time_point at) {
	g_requests.push_back({std::move(reason), at});
	g_request_count.store(g_requests.size(), std::memory_order_release);
}

} // namespace

bool OverlayCheck::Enabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_OVERLAY_CHECK");
		return text != nullptr && text[0] == '1';
	}();
	return enabled;
}

void RequestOverlayCheck(const char* reason, std::initializer_list<int> delays_ms) {
	if (!OverlayCheck::Enabled()) {
		return;
	}
	const auto       now = Clock::now();
	std::scoped_lock lock(g_mutex);
	std::erase_if(g_requests, [&](const auto& request) { return request.reason == reason; });
	g_request_count.store(g_requests.size(), std::memory_order_release);
	for (const int delay: delays_ms) {
		Add(reason, now + std::chrono::milliseconds(delay));
	}
}

OverlayCheck::~OverlayCheck() {
	Free();
}

bool OverlayCheck::Take(bool drawn) {
	if (m_state != State::Idle || g_request_count.load(std::memory_order_acquire) == 0) {
		return false;
	}
	{
		const auto       now = Clock::now();
		std::scoped_lock lock(g_mutex);
		const auto due = std::ranges::find_if(g_requests, [&](const auto& r) { return r.at <= now; });
		if (due == g_requests.end()) {
			return false;
		}
		m_reason = due->reason;
		g_requests.erase(due);
		g_request_count.store(g_requests.size(), std::memory_order_release);
	}
	if (!drawn) {
		LOGF("Overlay check (%s): this frame has no overlay to draw\n", m_reason.c_str());
		return false;
	}
	if (!m_readable) {
		LOGF("Overlay check (%s): the window's picture cannot be read back here\n",
		     m_reason.c_str());
		return false;
	}
	m_state = State::Taken;
	return true;
}

bool OverlayCheck::Allocate(vk::DeviceSize size) {
	if (m_buffer != VK_NULL_HANDLE && m_size >= size) {
		return true;
	}
	Free();
	vk::BufferCreateInfo buffer {};
	buffer.size  = size;
	buffer.usage = vk::BufferUsageFlagBits::eTransferDst;
	VmaAllocationCreateInfo allocation {};
	allocation.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
	allocation.flags =
	    VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
	VmaAllocationInfo info {};
	if (vmaCreateBuffer(m_graphics.allocator, reinterpret_cast<const VkBufferCreateInfo*>(&buffer),
	                    &allocation, &m_buffer, &m_allocation, &info) != VK_SUCCESS) {
		m_buffer     = VK_NULL_HANDLE;
		m_allocation = nullptr;
		return false;
	}
	m_mapped = info.pMappedData;
	m_size   = size;
	return true;
}

void OverlayCheck::Free() {
	if (m_buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(m_graphics.allocator, m_buffer, m_allocation);
	}
	m_buffer     = VK_NULL_HANDLE;
	m_allocation = nullptr;
	m_mapped     = nullptr;
	m_size       = 0;
}

void OverlayCheck::Copy(vk::CommandBuffer command, vk::Image image, vk::Extent2D extent,
                        vk::Format format, bool after) {
	if (m_state != State::Taken) {
		return;
	}
	if (!after) {
		m_extent = extent;
		m_format = format;
		m_step   = std::max(1u, (extent.height + MAX_ROWS - 1u) / MAX_ROWS);
		m_rows   = extent.height / m_step;
		// Every swapchain format in use has 4 bytes per pixel.
		if (!Allocate(static_cast<vk::DeviceSize>(extent.width) * m_rows * 4u * 2u)) {
			LOGF("Overlay check (%s): no memory for the picture\n", m_reason.c_str());
			m_state = State::Idle;
			return;
		}
	}

	vk::ImageMemoryBarrier barrier {};
	barrier.srcAccessMask       = vk::AccessFlagBits::eColorAttachmentWrite;
	barrier.dstAccessMask       = vk::AccessFlagBits::eTransferRead;
	barrier.oldLayout           = vk::ImageLayout::eColorAttachmentOptimal;
	barrier.newLayout           = vk::ImageLayout::eTransferSrcOptimal;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.image               = image;
	barrier.subresourceRange    = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
	command.pipelineBarrier(vk::PipelineStageFlagBits::eColorAttachmentOutput,
	                        vk::PipelineStageFlagBits::eTransfer, vk::DependencyFlags {}, 0,
	                        nullptr, 0, nullptr, 1, &barrier);

	const vk::DeviceSize             row_bytes = static_cast<vk::DeviceSize>(extent.width) * 4u;
	std::vector<vk::BufferImageCopy> copies(m_rows);
	for (uint32_t row = 0; row < m_rows; row++) {
		auto& copy            = copies[row];
		copy.bufferOffset     = row_bytes * (row + (after ? m_rows : 0u));
		copy.imageSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1};
		copy.imageOffset = vk::Offset3D {0, static_cast<int32_t>(row * m_step + m_step / 2u), 0};
		copy.imageExtent = vk::Extent3D {extent.width, 1, 1};
	}
	command.copyImageToBuffer(image, vk::ImageLayout::eTransferSrcOptimal, vk::Buffer(m_buffer),
	                          static_cast<uint32_t>(copies.size()), copies.data());

	barrier.srcAccessMask = {};
	barrier.dstAccessMask =
	    vk::AccessFlagBits::eColorAttachmentRead | vk::AccessFlagBits::eColorAttachmentWrite;
	barrier.oldLayout = vk::ImageLayout::eTransferSrcOptimal;
	barrier.newLayout = vk::ImageLayout::eColorAttachmentOptimal;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                        vk::PipelineStageFlagBits::eColorAttachmentOutput,
	                        vk::DependencyFlags {}, 0, nullptr, 0, nullptr, 1, &barrier);
	if (!after) {
		return;
	}

	vk::BufferMemoryBarrier to_host {};
	to_host.srcAccessMask       = vk::AccessFlagBits::eTransferWrite;
	to_host.dstAccessMask       = vk::AccessFlagBits::eHostRead;
	to_host.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	to_host.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	to_host.buffer              = vk::Buffer(m_buffer);
	to_host.offset              = 0;
	to_host.size                = VK_WHOLE_SIZE;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost,
	                        vk::DependencyFlags {}, 0, nullptr, 1, &to_host, 0, nullptr);
	m_state = State::Recorded;
}

void OverlayCheck::Submitted(uint64_t tick) {
	if (m_state == State::Recorded) {
		m_tick  = tick;
		m_state = State::Submitted;
	}
}

void OverlayCheck::Collect(CommandScheduler& scheduler) {
	if (m_state != State::Submitted || !scheduler.IsFree(m_tick)) {
		return;
	}
	m_state = State::Idle;
	vmaInvalidateAllocation(m_graphics.allocator, m_allocation, 0, VK_WHOLE_SIZE);
	m_number++;
	Report();
}

void OverlayCheck::Release() {
	if (m_state != State::Idle) {
		// Its copy went with the old swapchain: check the new one.
		std::scoped_lock lock(g_mutex);
		Add(m_reason, Clock::now());
		m_state = State::Idle;
	}
	Free();
}

void OverlayCheck::Report() const {
	const auto*  before = static_cast<const uint32_t*>(m_mapped);
	const auto   width  = m_extent.width;
	const size_t count  = static_cast<size_t>(width) * m_rows;
	const auto*  after  = before + count;
	const auto&  want   = m_summary;
	const float  slack  = static_cast<float>(m_step);

	size_t   changed = 0;
	size_t   inside  = 0;
	size_t   expected = 0;
	uint32_t left    = width;
	uint32_t right   = 0;
	uint32_t top     = m_extent.height;
	uint32_t bottom  = 0;
	for (uint32_t row = 0; row < m_rows; row++) {
		const uint32_t y     = row * m_step + m_step / 2u;
		const auto     fy    = static_cast<float>(y);
		const bool     y_hit = fy >= want.top - slack && fy <= want.bottom + slack;
		for (uint32_t x = 0; x < width; x++) {
			const auto   fx   = static_cast<float>(x);
			const bool   here = y_hit && fx >= want.left - slack && fx <= want.right + slack;
			const size_t i    = static_cast<size_t>(row) * width + x;
			expected += here ? 1u : 0u;
			if (before[i] == after[i]) {
				continue;
			}
			changed++;
			inside += here ? 1u : 0u;
			left   = std::min(left, x);
			right  = std::max(right, x);
			top    = std::min(top, y);
			bottom = std::max(bottom, y);
		}
	}
	const char* verdict = changed == 0                       ? "NOTHING WAS DRAWN"
	                      : (changed - inside) * 10 > changed ? "DRAWN IN THE WRONG PLACE"
	                      : inside * 20 < expected            ? "ONLY A SMALL PART WAS DRAWN"
	                                                          : "drawn where it should be";
	LOGF("Overlay check %u (%s): %s. Window %ux%u %s, positions from %s; %u lists, %u commands, "
	     "%u points\n",
	     m_number, m_reason.c_str(), verdict, width, m_extent.height,
	     vk::to_string(m_format).c_str(), want.own_positions ? "the emulator" : "push constants",
	     want.lists, want.commands, want.vertices);
	LOGF("Overlay check %u: should cover x %.0f-%.0f y %.0f-%.0f; picture changed in x %u-%u y "
	     "%u-%u, %zu of %zu sampled pixels, %zu of them in the right area (%zu)\n",
	     m_number, want.left, want.right, want.top, want.bottom, changed != 0 ? left : 0u, right,
	     changed != 0 ? top : 0u, bottom, changed, count, inside, expected);
	WritePicture(after);
}

void OverlayCheck::WritePicture(const uint32_t* pixels) const {
	const uint32_t width  = m_extent.width / m_step;
	const uint32_t height = m_rows;
	if (width == 0 || height == 0) {
		return;
	}
	const uint32_t       row_bytes = (width * 3u + 3u) & ~3u;
	const uint32_t       header    = 54;
	std::vector<uint8_t> file(header + static_cast<size_t>(row_bytes) * height, 0);
	const auto           put = [&](size_t at, uint32_t value, size_t bytes) {
		for (size_t i = 0; i < bytes; i++) {
			file[at + i] = static_cast<uint8_t>(value >> (8u * i));
		}
	};
	file[0] = 'B';
	file[1] = 'M';
	put(2, static_cast<uint32_t>(file.size()), 4);
	put(10, header, 4);
	put(14, 40, 4);
	put(18, width, 4);
	put(22, height, 4);
	put(26, 1, 2);
	put(28, 24, 2);
	put(34, row_bytes * height, 4);
	const bool     ten_bits = IsHdrSwapchainFormat(m_format);
	const uint32_t bits     = ten_bits ? 10u : 8u;
	const bool     red_low  = m_format == vk::Format::eR8G8B8A8Unorm ||
	                     m_format == vk::Format::eA2B10G10R10UnormPack32;
	for (uint32_t y = 0; y < height; y++) {
		// Bottom row first.
		size_t at = header + static_cast<size_t>(row_bytes) * (height - 1u - y);
		for (uint32_t x = 0; x < width; x++) {
			const uint32_t pixel =
			    pixels[static_cast<size_t>(y) * m_extent.width + x * m_step + m_step / 2u];
			const auto channel = [&](uint32_t index) {
				return static_cast<uint8_t>(pixel >> (bits * index + bits - 8u));
			};
			file[at++] = channel(red_low ? 2 : 0);
			file[at++] = channel(1);
			file[at++] = channel(red_low ? 0 : 2);
		}
	}
	std::error_code error;
	std::filesystem::create_directories("_capture", error);
	const auto    path = "_capture/overlay_" + std::to_string(m_number) + "_" + m_reason + ".bmp";
	std::ofstream out(path, std::ios::binary);
	out.write(reinterpret_cast<const char*>(file.data()), static_cast<std::streamsize>(file.size()));
	LOGF("Overlay check %u: %s %s\n", m_number, out ? "picture saved to" : "could not write",
	     path.c_str());
}

} // namespace Libs::Graphics
