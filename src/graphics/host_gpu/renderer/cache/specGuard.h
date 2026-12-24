#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_SPECGUARD_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_SPECGUARD_H_

#include "graphics/host_gpu/renderer/commandStream.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <cstdint>
#include <deque>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics {

class Buffer;
class StreamBuffer;
class CommandBuffer;
class CommandScheduler;
struct GraphicContext;

// KYTY_SPEC_SRT=1: guarded speculation of SRT walker reads.
//
// A draw's SRT walker often reads guest words that an earlier dispatch of the same frame writes,
// so the GPU thread waited for the GPU before every such draw. Those words mostly hold the same
// value frame after frame. Once a word has kept its value across a few such waits, the walker
// reads it without waiting; the draw then records a guard: right before it, a compute pass
// compares every speculated word, now written, with the value used, and conditional rendering
// skips the draw on any mismatch (one wrong frame of that draw instead of a wait). A mismatch
// stops speculation on its words for a while.
class SpecGuard {
public:
	SpecGuard(GraphicContext& graphics, CommandScheduler& scheduler);
	~SpecGuard();
	SpecGuard(const SpecGuard&)            = delete;
	SpecGuard& operator=(const SpecGuard&) = delete;

	[[nodiscard]] static bool Requested();
	// KYTY_SPEC_SRT=2: decides as usual but still waits, and counts how often a speculated value
	// would have been wrong. No guards are recorded.
	[[nodiscard]] static bool DryRun();
	// KYTY_SPEC_SRT=3 (diagnostic): uses speculated values without guards.
	[[nodiscard]] static bool Unguarded();
	void RecordDry(bool matched) { (matched ? m_dry_hits : m_dry_misses)++; }

	// The draw or dispatch about to be prepared: forgets the last one's speculation.
	void BeginWork() { m_entries.clear(); m_addresses.clear(); }
	// Whether the word at `vaddr` may be read now; when it may, records it with its value.
	[[nodiscard]] bool TrySpeculate(uint64_t vaddr, uint64_t device_address, uint32_t value);
	// A wait that read the word: whether it kept the value it had before the wait.
	void Learn(uint64_t vaddr, bool unchanged);
	// KYTY_SPEC_SRT=3: a guess found wrong after the fact. The word changes now and then, so every
	// later guess risks another wrong frame: it is never guessed again.
	void Ban(uint64_t vaddr);

	[[nodiscard]] bool HasGuard() const { return !m_entries.empty(); }
	// Outside rendering, before the work binds anything on the compute bind point.
	void EmitGuard(CommandBuffer& buffer, StreamBuffer& stream);
	// Around the guarded draw or dispatch commands.
	void BeginCondition(const CommandStream& command);
	void EndCondition(const CommandStream& command);

	// Reads completed predicates; a skipped draw bans its words.
	void Poll();

private:
	struct Entry {
		uint64_t address  = 0;
		uint32_t expected = 0;
		uint32_t slot     = 0;
	};
	struct Stat {
		uint32_t stable       = 0;
		uint64_t banned_until = 0;
	};
	struct Pending {
		uint64_t              tick = 0;
		uint32_t              slot = 0;
		std::vector<uint64_t> addresses;
	};

	static constexpr uint32_t Slots         = 1u << 14u;
	static constexpr uint32_t StableNeeded  = 3;
	static constexpr uint64_t BanTicks      = 2000;

	GraphicContext&                  m_graphics;
	CommandScheduler&                m_scheduler;
	std::unique_ptr<Buffer>          m_predicates;
	vk::DescriptorSetLayout          m_layout          = nullptr;
	vk::PipelineLayout               m_pipeline_layout = nullptr;
	vk::Pipeline                     m_pipeline        = nullptr;
	std::unordered_map<uint64_t, Stat> m_stats;
	std::unordered_set<uint64_t>     m_banned; // Kept when m_stats is cleared.
	std::vector<Entry>               m_entries;
	std::vector<uint64_t>            m_addresses;
	std::deque<Pending>              m_pending;
	uint32_t                         m_next_slot = 0;
	uint32_t                         m_slot      = 0; // The current guard's slot.
	bool                             m_condition = false;
	uint64_t                         m_guards = 0, m_skips = 0, m_speculated = 0;
	uint64_t                         m_report_tick = 0;
	uint64_t                         m_dry_hits = 0, m_dry_misses = 0;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_SPECGUARD_H_
