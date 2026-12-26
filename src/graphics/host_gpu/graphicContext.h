#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICCONTEXT_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICCONTEXT_H_

#include "common/abi.h"
#include "common/common.h"
#include "common/threads.h"
#include "graphics/host_gpu/vulkanCommon.h" // IWYU pragma: export

#include <atomic>
#include <string>
#include <thread>
#include <unordered_map>
#include <map>
#include <mutex>
#include <span>
#include <tuple>
#include <vector>
#include <vk_mem_alloc.h>

namespace Libs::Graphics {

struct VulkanImage;

inline constexpr uint32_t VULKAN_TARGET_API_VERSION = VK_API_VERSION_1_3;

// KYTY_KEEP_FREED=<sum>, to find what is freed while the GPU still reads it: nothing of these
// kinds is ever destroyed or used again, so memory runs out after some minutes.
enum class Freed : uint32_t { Buffers = 1, Images = 2, DescriptorPools = 4, CommandBuffers = 8 };
bool KeepsFreed(Freed kind);

// KYTY_LATE_GC: device memory in use and the levels the caches start to free at (pressure) and free
// hard at (critical), from the driver's current budget.
struct GcLevels {
	uint64_t budget   = 0;
	uint64_t used     = 0; // Without pooled images and the spare block.
	uint64_t slack    = 0; // Free space inside the allocator's blocks, part of used.
	uint64_t pressure = 0;
	uint64_t critical = 0;
};

struct GraphicContext {
	vk::Instance                       instance                              = nullptr;
	vk::DebugUtilsMessengerEXT         debug_messenger                       = nullptr;
	vk::PhysicalDevice                 physical_device                       = nullptr;
	vk::PhysicalDeviceProperties       physical_device_properties            = {};
	vk::PhysicalDeviceMemoryProperties physical_device_memory_properties     = {};
	vk::Device                         device                                = nullptr;
	VmaAllocator                       allocator                             = nullptr;
	// KYTY_IMAGE_POOL: the creation key of each live image that may be pooled when deleted.
	std::unordered_map<VmaAllocation, std::string> m_pool_keys;
	bool                               memory_budget_ext_enabled             = false;
	// VK_EXT_device_fault: on device loss, the driver reports why (fault addresses, vendor info).
	bool                               device_fault_enabled                  = false;
	// VK_AMD_buffer_marker, only for KYTY_GPU_MARKERS.
	bool                               buffer_marker_enabled                 = false;
	// VK_EXT_graphics_pipeline_library, only for KYTY_PREPARE_SHADERS and KYTY_PIPELINE_HALVES.
	bool                               pipeline_library_enabled              = false;
	// Its parts join without compiling.
	bool                               pipeline_library_fast_linking         = false;
	bool                               pipeline_cache_control_enabled        = false;
	bool                               external_memory_host_enabled          = false;
	bool                               compute_subgroup_size_control_enabled = false;
	bool                               shader_image_int64_atomics_enabled    = false;
	bool                               attachment_feedback_loop_enabled      = false;
	bool                               provoking_vertex_last_enabled         = false;
	bool                               maintenance8_enabled                  = false;
	bool                               robust_buffer_access_enabled          = false;
	bool                               ray_query_enabled                     = false;
	bool                               r8_srgb_views                         = false;
	bool                               r8g8_srgb_views                       = false;
	bool                               r4g4b4a4_render_targets               = false;
	bool                               conditional_rendering_enabled         = false;
	bool                               sampler_filter_minmax_enabled         = false;
	bool                               occlusion_queries_enabled             = false;
	bool                               occlusion_query_precise_enabled       = false;
	bool                               supports_block_texel_view              = false;
	bool                                      mesh_shader_enabled                   = false;
	vk::PhysicalDeviceMeshShaderPropertiesEXT mesh_shader_properties                = {};
	uint32_t                           subgroup_size                         = 0;
	uint32_t                           min_subgroup_size                     = 0;
	uint32_t                           max_subgroup_size                     = 0;
	uint32_t                           max_push_descriptors                  = 0;
	uint32_t                           device_clock_period_ps                = 0;
	vk::DescriptorSetLayout            image_heap_layout                     = nullptr;
	Common::Mutex                      queue_mutex;
	uint32_t                           queue_family = static_cast<uint32_t>(-1);
	vk::Queue                          queue        = nullptr;
	// KYTY_SUBMIT_THREAD: submissions of the rendering that were queued for the recording thread,
	// and those of them that reached the driver.
	std::atomic<uint64_t>              submissions_queued {0};
	std::atomic<uint64_t>              submissions_done {0};

	// Before any other use of the queue, and before taking queue_mutex, which the recording thread
	// needs: everything submitted so far is in the queue, in its order.
	void WaitForQueuedSubmissions() const {
		const auto queued = submissions_queued.load(std::memory_order_acquire);
		while (submissions_done.load(std::memory_order_acquire) < queued) {
			std::this_thread::yield();
		}
	}

	[[nodiscard]] const vk::PhysicalDeviceProperties& GetPhysicalDeviceProperties() const {
		return physical_device_properties;
	}

	[[nodiscard]] vk::FormatProperties GetFormatProperties(vk::Format format) const {
		std::scoped_lock lock(m_format_properties_mutex);
		auto [it, inserted] = m_format_properties.try_emplace(format);
		if (inserted) {
			physical_device.getFormatProperties(format, &it->second);
		}
		return it->second;
	}

	// Sampled views of format filter linearly, as guest samplers may.
	[[nodiscard]] bool SamplesFiltered(vk::Format format) const {
		constexpr vk::FormatFeatureFlags features =
		    vk::FormatFeatureFlagBits::eSampledImage |
		    vk::FormatFeatureFlagBits::eSampledImageFilterLinear;
		return (GetFormatProperties(format).optimalTilingFeatures & features) == features;
	}

	[[nodiscard]] vk::Result GetImageFormatProperties(vk::Format format, vk::ImageType type,
	                                                  vk::ImageTiling            tiling,
	                                                  vk::ImageUsageFlags        usage,
	                                                  vk::ImageCreateFlags       flags,
	                                                  vk::ImageFormatProperties* properties) const {
		using Key = std::tuple<vk::Format, vk::ImageType, vk::ImageTiling, vk::ImageUsageFlags,
		                       vk::ImageCreateFlags>;
		std::scoped_lock lock(m_image_format_properties_mutex);
		auto [it, inserted] =
		    m_image_format_properties.try_emplace(Key {format, type, tiling, usage, flags});
		if (inserted) {
			it->second.first = physical_device.getImageFormatProperties(format, type, tiling, usage,
			                                                            flags, &it->second.second);
		}
		if (properties != nullptr) {
			*properties = it->second.second;
		}
		return it->second.first;
	}

	[[nodiscard]] bool SupportsComputeWave64() const noexcept {
		return subgroup_size == 64u || compute_subgroup_size_control_enabled;
	}

	[[nodiscard]] vk::DeviceSize StorageMinAlignment() const {
		const auto alignment = physical_device_properties.limits.minStorageBufferOffsetAlignment;
		return alignment != 0 ? alignment : 1;
	}

	[[nodiscard]] bool CreateAllocator();
	void               DestroyAllocator();
	void               LogMemoryBudget() const;
	[[nodiscard]] bool CanReportMemoryUsage() const noexcept { return memory_budget_ext_enabled; }
	[[nodiscard]] uint64_t GetDeviceMemoryUsage() const;
	[[nodiscard]] uint64_t GetTotalMemoryBudget() const;

	struct HeapUsage {
		uint64_t usage        = 0; // Whole process, as reported by VK_EXT_memory_budget.
		uint64_t budget       = 0;
		uint32_t allocations  = 0;
		bool     device_local = false;
	};
	[[nodiscard]] uint32_t GetHeapUsage(std::span<HeapUsage, VK_MAX_MEMORY_HEAPS> heaps) const;
	// `reusable`: the caller overwrites every texel before reading any (KYTY_IMAGE_POOL may then hand
	// it an image that still holds another image's contents). `clears_recycled`: the caller clears
	// the image when it comes back with `recycled` set (KYTY_TARGET_POOL).
	[[nodiscard]] bool     CreateImage(const vk::ImageCreateInfo& info, VulkanImage& image,
	                                   bool reusable = false, bool clears_recycled = false);
	// Device memory of deleted images kept for reuse.
	[[nodiscard]] uint64_t GetPooledImageBytes() const;
	// Frees them; false when there were none.
	bool                   FreePooledImages() const;
	// KYTY_REQUIRE_VRAM on a discrete GPU: images and device-local buffers use system memory only
	// when video memory stays full after the pooled images are freed.
	[[nodiscard]] bool     RequiresVideoMemory() const;
	[[nodiscard]] bool     IsInSystemMemory(VmaAllocation allocation) const;
	// Counts a new device-local buffer when it got system memory.
	void                   NoteDeviceBuffer(VmaAllocation allocation, uint64_t size) const;
	// KYTY_LIVE_BUDGET: the caches set their collection levels from the driver's current budget,
	// keeping room for the largest single allocation seen (TLOU Part II: 0.4-5 GB requests).
	static void            NoteLargeRequest(uint64_t bytes);
	[[nodiscard]] static uint64_t LargestRequest();
	[[nodiscard]] GcLevels GetGcLevels() const;
	// Each frame: how much memory pooled images and the spare block may take.
	void                   UpdateMemoryRoom() const;
	void                   DeleteImage(VulkanImage& image);

	uint32_t screen_width  = 0;
	uint32_t screen_height = 0;

private:
	mutable std::mutex                                 m_format_properties_mutex;
	mutable std::map<vk::Format, vk::FormatProperties> m_format_properties;
	mutable std::mutex                                 m_image_format_properties_mutex;
	mutable std::map<std::tuple<vk::Format, vk::ImageType, vk::ImageTiling, vk::ImageUsageFlags,
	                            vk::ImageCreateFlags>,
	                 std::pair<vk::Result, vk::ImageFormatProperties>>
	    m_image_format_properties;
};

struct VulkanImageState {
	vk::PipelineStageFlags2 pl_stage    = vk::PipelineStageFlagBits2::eAllCommands;
	vk::AccessFlags2        access_mask = vk::AccessFlagBits2::eNone;
	vk::ImageLayout         layout      = vk::ImageLayout::eUndefined;
};

struct VulkanImage {
	VulkanImage() = default;
	KYTY_CLASS_NO_COPY(VulkanImage);

	vk::Format                    format      = vk::Format::eUndefined;
	vk::ImageType                 image_type  = vk::ImageType::e2D;
	vk::Extent3D                  extent      = {1, 1, 1};
	uint32_t                      layers      = 1;
	uint32_t                      mip_levels  = 1;
	uint32_t                      samples     = 1;
	bool                          recycled    = false; // Holds a deleted image's texels.
	vk::ImageUsageFlags           usage       = {};
	vk::ImageCreateFlags          flags       = {};
	vk::Image                     image       = nullptr;
	VulkanImageState              state;
	std::vector<VulkanImageState> subresource_states;
	VmaAllocation                allocation = nullptr;
};



} // namespace Libs::Graphics

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICCONTEXT_H_ */
