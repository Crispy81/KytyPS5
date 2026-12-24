#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINEPARTS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINEPARTS_H_

#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/shaderPrepare.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

// Graphics pipelines made of parts the card builds apart (VK_EXT_graphics_pipeline_library). A
// vertex or pixel shader can then be built before anyone knows which shader it will be drawn with,
// and joining finished parts takes a fraction of a millisecond.
namespace Libs::Graphics {

enum class PipelinePart : uint8_t { VertexInput, Vertex, Pixel, Output };

// Parts are built without knowing each other's descriptors, so each stage has a set of its own.
inline constexpr uint32_t PartVertexSet    = 0;
inline constexpr uint32_t PartPixelSet     = 1;
inline constexpr uint32_t PartImageHeapSet = 2;
// Guest geometry shaders run as mesh shaders, which take the vertex shader's part. Off without the
// card's support or with KYTY_HALVES_MESH=0.
[[nodiscard]] bool MeshPartsEnabled(const GraphicContext& graphics);
// Of every part, whatever its stage: the layouts of joined parts must agree.
[[nodiscard]] vk::ShaderStageFlags PartPushStages(const GraphicContext& graphics);

// `key` with only what the part depends on; the driver sees the same input for equal keys.
[[nodiscard]] GraphicsPipelineKey PartKey(PipelinePart part, const GraphicsPipelineKey& key);
// The stage's code using the part's sets instead of the sets of whole pipelines.
[[nodiscard]] std::vector<uint32_t> PartCode(PipelinePart part, std::span<const uint32_t> spirv);
// Null module: a set without bindings.
[[nodiscard]] vk::DescriptorSetLayout CreatePartSetLayout(const GraphicContext& graphics,
                                                          const ShaderModule*   module);
// A part's layout has null for the other stage's set; the joined pipeline's has both.
[[nodiscard]] vk::PipelineLayout CreatePartLayout(const GraphicContext&   graphics,
                                                  vk::DescriptorSetLayout vertex,
                                                  vk::DescriptorSetLayout pixel);
// `key` comes from PartKey. `module` describes the stage and `code` is made from PartCode; both are
// null for the output part and for a missing pixel shader, and `code` for the vertex input.
// `cached_only` gives null instead of compiling (needs pipeline_cache_control_enabled).
[[nodiscard]] vk::Pipeline CreatePipelinePart(const GraphicContext& graphics, PipelinePart part,
                                              const GraphicsPipelineKey& key,
                                              const ShaderModule* module, vk::ShaderModule code,
                                              vk::PipelineLayout layout, vk::PipelineCache cache,
                                              bool cached_only);
// In the order of PipelinePart; a mesh shader has no vertex input.
[[nodiscard]] vk::Pipeline JoinPipelineParts(const GraphicContext&         graphics,
                                             std::span<const vk::Pipeline> parts,
                                             vk::PipelineLayout            layout);

// `spirv` when something needs a module's code after its compile; null otherwise.
[[nodiscard]] std::shared_ptr<const std::vector<uint32_t>>
KeepSpirv(const std::vector<uint32_t>& spirv);

// The file `ShaderPrepare` leaves for the running title: a driver cache holding every shader it
// built. Read-only while playing, so the game's own driver cache stays small.
[[nodiscard]] std::filesystem::path PreparedCachePath(const std::string& title_id);
// The file's bytes if this card and driver wrote it; empty otherwise.
[[nodiscard]] std::vector<uint8_t> ReadDriverCacheFile(const GraphicContext&        graphics,
                                                       const std::filesystem::path& path,
                                                       std::string&                 problem);
// Through a temporary file, so the old one stays until the new one is complete.
bool WriteDriverCacheFile(const GraphicContext& graphics, const std::filesystem::path& path,
                          std::span<const uint8_t> payload);

// Which kind level 3 draws with now, and the card's time spent on command buffers begun with it.
namespace HalvesCompare {
[[nodiscard]] bool Joined();
void               AddCardTime(bool joined, uint64_t ns);
} // namespace HalvesCompare

// KYTY_PIPELINE_HALVES: 1 draws with joined parts as soon as they can be joined and changes to the
// whole pipeline once a worker has built it. 2 keeps every pipeline joined, to compare the speed
// of drawing. 3 builds both and changes between them every two seconds, logging the card's time per
// frame with each. 0 (default) builds whole pipelines only.
// The parts and compute shaders come from the prepared cache when it has them.
class PreparedPipelines {
public:
	enum class Compile {
		Never,  // Only what is ready or cached: for the GPU thread.
		Pixel,  // A missing pixel part too; without the vertex part a whole pipeline is as fast.
		Always,
	};

	PreparedPipelines(GraphicContext& graphics, vk::PipelineCache driver_cache,
	                  const std::string& title_id, ShaderPrepare::ListModules modules);
	~PreparedPipelines();
	KYTY_CLASS_NO_COPY(PreparedPipelines);

	// 0 without the setting or the card's support.
	[[nodiscard]] static int Level(const GraphicContext& graphics);
	// Whether anything here is switched on.
	[[nodiscard]] static bool Requested();

	// Fills `pipeline` with a joined one. False when a part would need more than `compile` allows.
	// Any thread. The modules must hold their SPIR-V.
	bool Join(PipelineCache::Pipeline& pipeline, const GraphicsPipelineKey& key,
	          const std::array<const ShaderModule*, 4>& stages, Compile compile);
	// Null unless the prepared cache has the shader.
	[[nodiscard]] vk::Pipeline Compute(vk::PipelineLayout layout, const ShaderModule& module);

	// GPU thread, for the log.
	void NoteDraw(bool joined);
	void NoteSwap() { m_swapped++; }
	void NoteInstant() { m_instant++; }

private:
	struct Part {
		std::mutex              mutex;
		vk::DescriptorSetLayout set      = nullptr;
		vk::PipelineLayout      layout   = nullptr;
		vk::Pipeline            pipeline = nullptr;
		bool                    missing  = false; // Not in the prepared cache.
	};
	struct KeyHash {
		size_t operator()(const GraphicsPipelineKey& key) const;
	};
	struct Counts {
		std::atomic<uint32_t> cached {0};
		std::atomic<uint32_t> compiled {0};
		std::atomic<uint32_t> missing {0};
	};

	Part* GetPart(PipelinePart part, const GraphicsPipelineKey& key, const ShaderModule* module,
	              bool compile, bool wait);
	vk::PipelineLayout GetLayout(const Part& vertex, const Part& pixel);
	void               Load(const std::filesystem::path& path, const std::string& title_id);
	void               Report();
	void               Alternate();

	GraphicContext&                m_graphics;
	vk::PipelineCache              m_driver_cache;
	std::atomic<VkPipelineCache>   m_prepared {VK_NULL_HANDLE};
	std::mutex                     m_mutex; // The maps.
	std::array<std::unordered_map<GraphicsPipelineKey, std::unique_ptr<Part>, KeyHash>, 4> m_parts;
	std::unordered_map<uint64_t, vk::PipelineLayout>                                       m_layouts;
	std::array<Counts, 4>          m_counts;
	Counts                         m_compute;
	std::atomic<uint32_t>          m_joined {0};
	std::atomic<uint64_t>          m_join_us {0};
	uint64_t                       m_joined_draws = 0; // What follows: GPU thread.
	uint64_t                       m_whole_draws  = 0;
	uint32_t                       m_swapped      = 0;
	uint32_t                       m_instant      = 0;
	std::chrono::steady_clock::time_point m_next_report;
	std::chrono::steady_clock::time_point m_next_change;
	uint64_t                       m_flips = 0; // At the last change.
	std::array<uint64_t, 2>        m_frames {}; // Drawn whole and joined, at level 3.
	std::array<uint64_t, 2>        m_card_ns {};
	std::string                    m_last_report;
	ShaderPrepare::ListModules     m_modules; // GPU thread.
	ShaderPrepare::MissLog         m_misses;
	std::jthread                   m_loader; // Last: ends before the rest goes.
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINEPARTS_H_
