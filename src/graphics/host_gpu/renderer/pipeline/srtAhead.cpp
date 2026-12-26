#include "graphics/host_gpu/renderer/pipeline/srtAhead.h"

#include "common/hostProfile.h"
#include "common/logging/log.h"
#include "common/threadUsage.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/host_gpu/renderer/bindingMemo.h"
#include "graphics/host_gpu/renderer/drawFeatures.h"
#include "graphics/host_gpu/renderer/srtFingerprint.h"
#include "graphics/shader/recompiler/ir/Serialize.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fmt/format.h>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <xxhash.h>

namespace Libs::Graphics::SrtAhead {

namespace IR = ShaderRecompiler::IR;

namespace {

enum class State : uint32_t { Queued, Running, Done, Failed, Cancelled };

constexpr uint32_t MaxUserData = 40;

// The inputs of a materialization. Padding-free, so it hashes and compares as bytes.
struct Key {
	uint64_t                          address = 0;
	uint32_t                          stage   = 0;
	uint32_t                          count   = 0;
	std::array<uint32_t, 3>           groups {};
	uint32_t                          has_groups = 0;
	std::array<uint32_t, MaxUserData> user_data {};

	bool operator==(const Key&) const = default;
	[[nodiscard]] uint64_t Hash() const { return XXH3_64bits(this, sizeof(*this)); }
};
static_assert(sizeof(Key) == 32u + MaxUserData * 4u);

// Guest words a job read one after another.
struct Run {
	uint64_t address = 0;
	uint32_t first   = 0; // In Job::words.
	uint32_t count   = 0;
	bool     table   = false;
};

} // namespace

struct Job {
	std::atomic<State>         state {State::Queued};
	std::atomic<uint32_t>      refs {0};
	ProgramInfo*               program = nullptr;
	Key                        key;
	uint64_t                   hash = 0;
	IR::ResourceSnapshot       snapshot;
	IR::ResourceSpecialization specialization;
	uint64_t                   fingerprint = 0; // Of the specialization made; 0: none.
	std::vector<Run>           runs;
	std::vector<uint32_t>      words;
	// For PrefetchAfter, which may look at a job that already serves another draw: only where to
	// fetch from. Jobs are never freed.
	std::atomic<Job*>          next {nullptr}; // Made after this one.
	std::atomic<const void*>   runs_at {nullptr};
	std::atomic<const void*>   words_at {nullptr};
};

namespace {

enum Stat : uint32_t {
	Lookups, Adopted, Reused, Missing, LateQueued, LateRunning, OtherProgram, JobFailed, Changed,
	NeedsHeap, IndirectArgs, Paused, Made, Repeated, Finished, Dropped, Heap, Unmapped, TooLong,
	PoolEmpty, Submissions, Behind, Draws, Dispatches, Unpublished, Unreadable, Malformed,
	WorkerNs, ScannerNs, CheckedWords, StatCount
};
constexpr const char* kStatNames[StatCount] = {
	"lookups", "adopted", "reused", "missing", "late-queued", "late-running", "other-program",
	"job-failed", "changed", "needs-heap", "indirect-args", "paused", "made", "repeated", "finished",
	"dropped", "heap", "unmapped", "too-long", "pool-empty", "submissions", "behind", "draws",
	"dispatches", "unpublished", "unreadable", "malformed", "worker-ns", "scanner-ns", "checked-words"};

struct Item {
	uint64_t sequence = 0;
	uint64_t address  = 0;
	uint64_t dwords   = 0;
	uint32_t queue    = 0;
	bool     reset    = false;
};

struct JobSlot {
	std::atomic<uint64_t> hash {0};
	std::atomic<uint64_t> tag {0}; // sequence << 8 | queue
	std::atomic<Job*>     job {nullptr};
};

struct ProgramSlot {
	std::atomic<uint64_t>     key {0}; // address << 8 | stage
	std::atomic<ProgramInfo*> program {nullptr};
};

constexpr uint32_t PoolSize     = 4096;  // Grows: every program keeps the job its tables came from.
constexpr uint32_t MaxPoolSize  = 32768;
constexpr uint32_t JobSlots     = 16384; // Power of two.
constexpr uint32_t JobProbes    = 8;
constexpr uint32_t ProgramSlots = 16384; // Power of two.
constexpr uint32_t ProgramProbes = 8;
constexpr uint32_t MaxQueues    = 256;
constexpr size_t   MaxJobWords  = 32u * 1024u; // Pooled jobs keep their buffers.
constexpr size_t   BatchJobs    = 16;

struct Shared {
	std::atomic<bool> running {false};
	std::atomic<bool> stopping {false};
	bool              started = false; // Queue lock.

	std::mutex              items_mutex;
	std::condition_variable items_ready;
	std::deque<Item>        items;

	std::mutex              jobs_mutex;
	std::condition_variable jobs_ready;
	std::deque<Job*>        jobs;

	std::mutex                        free_mutex;
	std::vector<std::unique_ptr<Job>> pool; // Scanner, after the start.
	std::vector<Job*>                 free;

	std::array<JobSlot, JobSlots>             slots;
	std::array<ProgramSlot, ProgramSlots>     programs;
	std::array<std::atomic<uint64_t>, MaxQueues> completed {};
	std::array<std::atomic<uint64_t>, StatCount> stats {};
	std::vector<std::thread>                  threads;
};

// Never destroyed: the threads may outlive static destruction when the process just exits.
Shared& G() {
	static auto* const shared = new Shared;
	return *shared;
}

void Count(Stat stat, uint64_t value = 1) {
	G().stats[stat].fetch_add(value, std::memory_order_relaxed);
}

// Counts of the GPU thread, apart from those the other threads write all the time.
struct alignas(64) OwnCounts {
	std::array<std::atomic<uint64_t>, StatCount> values {};
};
OwnCounts g_gpu_counts;

void CountOwn(Stat stat, uint64_t value = 1) {
	g_gpu_counts.values[stat].fetch_add(value, std::memory_order_relaxed);
}

void Prefetch(const void* address, size_t lines) {
#if defined(__clang__) || defined(__GNUC__)
	for (size_t i = 0; address != nullptr && i < lines; i++) {
		__builtin_prefetch(static_cast<const char*>(address) + i * 64u);
	}
#else
	(void)address;
	(void)lines;
#endif
}

void Release(Job* job) {
	if (job->refs.fetch_sub(1, std::memory_order_acq_rel) == 1u) {
		std::scoped_lock lock(G().free_mutex);
		G().free.push_back(job);
	}
}

uint64_t ProgramKey(uint64_t address, ShaderType stage) {
	return (address << 8u) | static_cast<uint64_t>(stage);
}

uint32_t ProgramHome(uint64_t key) {
	return static_cast<uint32_t>((key * 0x9E3779B97F4A7C15ull) >> 40u);
}

// Shaders that also get s0:s7, before their own user data.
bool HasPrefix(ShaderType stage) {
	return stage == ShaderType::Mesh || stage == ShaderType::TessellationControl;
}

// ---------------------------------------------------------------------------------------------
// Workers.

class Worker final: private IR::ImageHeapSource {
public:
	void Run() {
		::Common::HostProfile::g_muted = true;
		::Common::ThreadUsage::NameCurrentThread("kyty-srt-work");
		m_context.load     = Load;
		m_context.userdata = this;
		IR::SetCurrentSrtWalkContext(&m_context);
		auto&                         g = G();
		std::array<Job*, BatchJobs / 2> batch {};
		for (;;) {
			size_t count = 0;
			{
				std::unique_lock lock(g.jobs_mutex);
				g.jobs_ready.wait(lock, [&] { return !g.jobs.empty() || g.stopping.load(); });
				if (g.stopping.load()) {
					break;
				}
				while (count < batch.size() && !g.jobs.empty()) {
					batch[count++] = g.jobs.front();
					g.jobs.pop_front();
				}
			}
			const auto start = std::chrono::steady_clock::now();
			for (size_t i = 0; i < count; i++) {
				auto* job      = batch[i];
				auto  expected = State::Queued;
				if (job->state.compare_exchange_strong(expected, State::Running,
				                                       std::memory_order_acq_rel)) {
					const bool good = Process(*job);
					Count(good ? Finished : Dropped);
					job->state.store(good ? State::Done : State::Failed, std::memory_order_release);
				}
				Release(job);
			}
			Count(WorkerNs, static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
			                                          std::chrono::steady_clock::now() - start)
			                                          .count()));
		}
		IR::SetCurrentSrtWalkContext(nullptr);
	}

private:
	bool Process(Job& job) {
		m_job            = &job;
		m_context.failed = false;
		job.runs.clear();
		job.words.clear();
		job.fingerprint = 0;
		// The job may have served another program; a refresh in place expects its own leftovers.
		job.snapshot.buffers.clear();
		job.snapshot.images.clear();
		job.snapshot.samplers.clear();
		job.snapshot.user_data.clear();
		job.specialization.buffers.clear();
		job.specialization.images.clear();
		job.specialization.samplers.clear();
		const IR::SrtRuntime runtime {
		    .user_data                  = std::span(job.key.user_data).first(job.key.count),
		    .shader_base                = job.key.address,
		    .userdata                   = this,
		    .read_specialization_memory = ReadTable,
		    .workgroup_counts = job.key.has_groups != 0u ? std::span<const uint32_t>(job.key.groups)
		                                                 : std::span<const uint32_t>(),
		    .image_heap       = job.program->heap_present ? this : nullptr,
		};
		if (!IR::MaterializeResources(*job.program->plan, runtime, job.snapshot,
		                              job.specialization) ||
		    m_context.failed) {
			return false;
		}
		if (BindingMemo::MatchLevel() != 0) {
			// Field by field: the structs have padding.
			m_writer.bytes.clear();
			IR::IoAll(m_writer, job.specialization);
			job.fingerprint = XXH3_64bits(m_writer.bytes.data(), m_writer.bytes.size());
		}
		job.runs_at.store(job.runs.data(), std::memory_order_relaxed);
		job.words_at.store(job.words.data(), std::memory_order_relaxed);
		return true;
	}

	bool Read(uint64_t address, std::span<uint32_t> values, bool table) {
		if (m_context.failed) {
			return false;
		}
		if ((address & 3u) != 0u ||
		    !LibKernel::Memory::TryReadBacking(address, values.data(), values.size_bytes())) {
			return Fail(Unmapped);
		}
		auto& words = m_job->words;
		if (words.size() + values.size() > MaxJobWords) {
			return Fail(TooLong);
		}
		auto& runs = m_job->runs;
		if (runs.empty() || runs.back().table != table ||
		    runs.back().address + uint64_t {runs.back().count} * 4u != address) {
			runs.push_back({address, static_cast<uint32_t>(words.size()), 0u, table});
		}
		runs.back().count += static_cast<uint32_t>(values.size());
		words.insert(words.end(), values.begin(), values.end());
		return true;
	}

	bool Fail(Stat why) {
		if (!m_context.failed) {
			Count(why);
		}
		m_context.failed = true;
		return false;
	}

	static uint32_t Load(void* userdata, uint64_t address) {
		uint32_t value = 0;
		return static_cast<Worker*>(userdata)->Read(address, {&value, 1}, false) ? value : 0u;
	}

	static bool ReadTable(void* userdata, uint64_t address, std::span<uint32_t> values) {
		return static_cast<Worker*>(userdata)->Read(address, values, true);
	}

	// The heap keeps images of the GPU thread resident; such a program is left to it.
	bool Acquire(const IR::ImageHeapRequest&, IR::ImageHeapView&) override {
		m_job->program->needs_heap.store(true, std::memory_order_relaxed);
		return Fail(Heap);
	}

	IR::SrtWalkContext m_context;
	IR::Writer         m_writer;
	Job*               m_job = nullptr;
};

// ---------------------------------------------------------------------------------------------
// Scanner.

class Scanner {
public:
	void Run() {
		::Common::HostProfile::g_muted = true;
		::Common::ThreadUsage::NameCurrentThread("kyty-srt-scan");
		auto& g = G();
		for (;;) {
			Item item;
			{
				std::unique_lock lock(g.items_mutex);
				g.items_ready.wait(lock, [&] { return !g.items.empty() || g.stopping.load(); });
				if (g.stopping.load()) {
					return;
				}
				item = g.items.front();
				g.items.pop_front();
			}
			const auto start = std::chrono::steady_clock::now();
			Scan(item);
			Flush();
			Count(ScannerNs, static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
			                                           std::chrono::steady_clock::now() - start)
			                                           .count()));
		}
	}

private:
	struct Registers {
		std::array<uint32_t, Pm4::SH_NUM> sh {};
		uint64_t                          draw_args = 0;
	};
	static constexpr uint32_t WindowDwords = 1024;
	static constexpr uint32_t MaxDepth     = 8;
	struct Window {
		uint64_t                           address = 0;
		uint32_t                           count   = 0;
		std::array<uint32_t, WindowDwords> dwords {};
	};

	void Scan(const Item& item) {
		if (item.queue >= MaxQueues) {
			return;
		}
		auto& registers = m_registers[item.queue];
		if (registers == nullptr) {
			registers = std::make_unique<Registers>();
		}
		if (item.reset) {
			*registers = {};
			return;
		}
		if (item.dwords == 0) {
			return;
		}
		Count(Submissions);
		m_item    = item;
		m_state   = registers.get();
		m_packets = 0;
		m_chains  = 0;
		m_swept   = false;
		m_behind  = false;
		ScanList(item.address, item.dwords, 0);
	}

	// Register writes still matter when the GPU thread is already done with the list.
	bool GpuIsPast() {
		if (!m_behind && G().completed[m_item.queue].load(std::memory_order_relaxed) >= m_item.sequence) {
			m_behind = true;
			Count(Behind);
		}
		return m_behind;
	}

	const uint32_t* Fetch(Window& window, uint64_t address, uint32_t need, uint64_t available) {
		if (address >= window.address &&
		    address + uint64_t {need} * 4u <= window.address + uint64_t {window.count} * 4u) {
			return window.dwords.data() + (address - window.address) / 4u;
		}
		window.count = 0;
		for (const auto count: {static_cast<uint32_t>(std::min<uint64_t>(available, WindowDwords)), need}) {
			if (LibKernel::Memory::TryReadBacking(address, window.dwords.data(), uint64_t {count} * 4u)) {
				window.address = address;
				window.count   = count;
				return window.dwords.data();
			}
		}
		Count(Unreadable);
		return nullptr;
	}

	void ScanList(uint64_t address, uint64_t dwords, uint32_t depth) {
		if (depth >= MaxDepth) {
			Count(Malformed);
			return;
		}
		auto& window = m_windows[depth];
		window.count = 0;
		while (dwords != 0) {
			if (++m_packets > 4'000'000u || G().stopping.load(std::memory_order_relaxed)) {
				return;
			}
			const auto* packet = Fetch(window, address, 1, dwords);
			if (packet == nullptr) {
				return;
			}
			const auto header = packet[0];
			auto       length = uint64_t {1};
			if (header != 0x80000000u && Pm4::PacketSizeDw(header) != 1u) {
				length = KYTY_PM4_LEN(header);
				if (length > dwords) {
					Count(Malformed);
					return;
				}
				const auto opcode = (header >> 8u) & 0xffu;
				if (Interesting(opcode)) {
					packet = length <= WindowDwords
					             ? Fetch(window, address, static_cast<uint32_t>(length), dwords)
					             : nullptr;
					if (packet == nullptr) {
						return;
					}
					uint64_t   next = 0, next_dwords = 0;
					const bool chain = Packet(header, opcode, packet + 1,
					                          static_cast<uint32_t>(length) - 1u, length, next,
					                          next_dwords);
					if (next_dwords != 0) {
						if (chain) {
							// A list that polls by branching back to itself would never end here.
							if (++m_chains > 1024u) {
								Count(Malformed);
								return;
							}
							address      = next;
							dwords       = next_dwords;
							window.count = 0;
							continue;
						}
						ScanList(next, next_dwords, depth + 1u);
					}
					length = std::min(length, dwords);
				}
			}
			address += length * 4u;
			dwords -= length;
		}
	}

	static bool Interesting(uint32_t opcode) {
		switch (opcode) {
			case Pm4::IT_SET_BASE:
			case Pm4::IT_DISPATCH_DIRECT:
			case Pm4::IT_DRAW_INDIRECT:
			case Pm4::IT_DRAW_INDEX_INDIRECT:
			case Pm4::IT_DRAW_INDIRECT_MULTI:
			case Pm4::IT_DRAW_INDEX_INDIRECT_MULTI:
			case Pm4::IT_DRAW_INDEX_2:
			case Pm4::IT_DRAW_INDEX_OFFSET_2:
			case Pm4::IT_DRAW_INDEX_MULTI_INST:
			case Pm4::IT_DRAW_INDEX_AUTO:
			case Pm4::IT_INDIRECT_BUFFER:
			case Pm4::IT_SET_SH_REG:
			case Pm4::IT_SET_SH_REG_INDIRECT:
			case Pm4::IT_SET_UCONFIG_REG:
			case Pm4::IT_SET_UCONFIG_REG_INDEX: return true;
			default: return false;
		}
	}

	static uint64_t Address(uint32_t low, uint32_t high) {
		return (uint64_t {high} << 32u) | low;
	}

	static uint32_t RegisterOffset(uint32_t raw) { return raw & ~0x70000000u; }

	void SetRegister(uint32_t offset, uint32_t value) {
		if (offset < m_state->sh.size()) {
			m_state->sh[offset] = value;
		}
	}

	// True when next replaces the current list instead of nesting. length grows for a packet that
	// opens a block of fixed size.
	bool Packet(uint32_t header, uint32_t opcode, const uint32_t* body, uint32_t size, uint64_t& length,
	            uint64_t& next, uint64_t& next_dwords) {
		switch (opcode) {
			case Pm4::IT_SET_SH_REG: {
				const auto first = RegisterOffset(body[0]);
				if (first == Pm4::SH_NOP) {
					break;
				}
				for (uint32_t i = 1; i < size; i++) {
					SetRegister(first + i - 1u, body[i]);
				}
				break;
			}
			case Pm4::IT_SET_SH_REG_INDIRECT: {
				if (size < 4u) {
					break;
				}
				m_pairs.resize(size_t {body[3] & 0x3fffu} * 2u);
				if (m_pairs.empty()) {
					break;
				}
				if (!LibKernel::Memory::TryReadBacking(Address(body[0] & 0xfffffffcu, body[1]),
				                                       m_pairs.data(), m_pairs.size() * 4u)) {
					Count(Unreadable);
					break;
				}
				for (size_t i = 0; i < m_pairs.size(); i += 2) {
					const auto offset = RegisterOffset(m_pairs[i]);
					if (m_pairs[i] != 0xffffffffu && offset != Pm4::SH_NOP) {
						SetRegister(offset, m_pairs[i + 1]);
					}
				}
				break;
			}
			case Pm4::IT_SET_UCONFIG_REG:
			case Pm4::IT_SET_UCONFIG_REG_INDEX:
				if (size >= 2u && (KYTY_PM4_R(header) == 1u || m_item.queue != 0u) &&
				    body[0] == Pm4::SQ_THREAD_TRACE_USERDATA_2) {
					switch (body[1] & 0xff000000u) {
						case Pm4::USERDATA_TAG_FLIP: length = Pm4::FLIP_PACKET_DW; break;
						case Pm4::USERDATA_TAG_WAIT_FLIP_DONE: length = Pm4::WAIT_FLIP_DONE_PACKET_DW; break;
						case Pm4::USERDATA_TAG_RESET_QUEUE:
							if ((body[1] & Pm4::ResetQueueOp::ShState) != 0u) {
								m_state->sh.fill(0u);
							}
							break;
						default: break;
					}
				}
				break;
			case Pm4::IT_SET_BASE:
				// Shader type 0 names the draw arguments; dispatch arguments make no jobs.
				if (size >= 3u && (body[0] & 0xfu) == 1u && ((header >> 1u) & 1u) == 0u) {
					m_state->draw_args = Address(body[1] & ~7u, body[2] & 0xffffu);
				}
				break;
			case Pm4::IT_INDIRECT_BUFFER: return IndirectBuffer(body, size, next, next_dwords);
			case Pm4::IT_DISPATCH_DIRECT:
				if (size >= 4u) {
					Dispatch(body);
				}
				break;
			case Pm4::IT_DRAW_INDIRECT:
			case Pm4::IT_DRAW_INDEX_INDIRECT:
			case Pm4::IT_DRAW_INDIRECT_MULTI:
			case Pm4::IT_DRAW_INDEX_INDIRECT_MULTI: DrawIndirect(opcode, body, size); break;
			default: Draw(); break;
		}
		return false;
	}

	bool IndirectBuffer(const uint32_t* body, uint32_t size, uint64_t& next, uint64_t& next_dwords) {
		if (size == 3u) {
			next        = Address(body[0] & ~3u, body[1]);
			next_dwords = body[2] & 0xfffffu;
			return (body[2] & (1u << 20u)) != 0u;
		}
		if (size != 13u) {
			Count(Malformed);
			return false;
		}
		// A conditional branch, decided by the value the memory holds now.
		uint64_t value = 0;
		if (!LibKernel::Memory::TryReadBacking(Address(body[1] & 0xfffffff8u, body[2]), &value, sizeof(value))) {
			Count(Unreadable);
			return false;
		}
		value &= Address(body[3], body[4]);
		const auto reference = Address(body[5], body[6]);
		bool       taken     = true;
		switch ((body[0] >> 8u) & 7u) {
			case 1: taken = value < reference; break;
			case 2: taken = value <= reference; break;
			case 3: taken = value == reference; break;
			case 4: taken = value != reference; break;
			case 5: taken = value >= reference; break;
			case 6: taken = value > reference; break;
			default: break;
		}
		if (taken) {
			next        = Address(body[7] & ~3u, body[8]);
			next_dwords = body[9] & 0xfffffu;
		} else if ((body[0] & 3u) == 2u) {
			next        = Address(body[10] & ~3u, body[11]);
			next_dwords = body[12] & 0xfffffu;
		}
		return true;
	}

	[[nodiscard]] uint64_t ShaderAddress(uint32_t low) const {
		const auto& sh = m_state->sh;
		return (uint64_t {sh[low]} << 8u) | (uint64_t {sh[low + 1u] & 0xffu} << 40u);
	}

	void Draw() {
		Count(Draws);
		if (GpuIsPast()) {
			return;
		}
		Make(ShaderAddress(PgmPs), ShaderType::Pixel, nullptr);
		const auto geometry = ShaderAddress(PgmEs);
		Make(geometry, ShaderType::Vertex, nullptr);
		Make(geometry, ShaderType::Mesh, nullptr);
		if (const auto local = ShaderAddress(PgmLs); local != 0) {
			Make(local, ShaderType::Local, nullptr);
			Make(ShaderAddress(PgmHs), ShaderType::TessellationControl, nullptr);
			Make(geometry, ShaderType::TessellationEvaluation, nullptr);
		}
	}

	void Dispatch(const uint32_t* body) {
		Count(Dispatches);
		if (GpuIsPast()) {
			return;
		}
		std::array<uint32_t, 3> groups {body[0], body[1], body[2]};
		if ((body[3] & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0u) {
			for (uint32_t axis = 0; axis < 3u; axis++) {
				const auto size = std::max(m_state->sh[Pm4::COMPUTE_NUM_THREAD_X + axis], 1u);
				groups[axis]    = groups[axis] / size + (groups[axis] % size != 0u ? 1u : 0u);
			}
		}
		Make(ShaderAddress(Pm4::COMPUTE_PGM_LO), ShaderType::Compute, groups.data());
	}

	void DrawIndirect(uint32_t opcode, const uint32_t* body, uint32_t size) {
		const bool indexed =
		    opcode == Pm4::IT_DRAW_INDEX_INDIRECT || opcode == Pm4::IT_DRAW_INDEX_INDIRECT_MULTI;
		const bool multi =
		    opcode == Pm4::IT_DRAW_INDIRECT_MULTI || opcode == Pm4::IT_DRAW_INDEX_INDIRECT_MULTI;
		if (size < (multi ? 9u : 4u)) {
			return;
		}
		const auto flags    = multi ? body[3] : body[2];
		const auto vertex   = body[1] & 0xffffu;
		const auto instance = body[2] & 0xffffu;
		const auto first    = indexed && (flags & (1u << 28u)) != 0u ? body[1] >> 16u : uint32_t {Pm4::SH_NOP};
		const auto ordinal  = multi && (flags & (1u << 31u)) != 0u ? flags & 0xffffu : uint32_t {Pm4::SH_NOP};
		const auto on_gpu   = [](uint32_t offset) {
            return offset == Pm4::SH_NOP || offset - Pm4::SPI_SHADER_USER_DATA_GS_0 < 32u;
		};
		if (first == Pm4::SH_NOP && ordinal == Pm4::SH_NOP && on_gpu(vertex) && on_gpu(instance)) {
			Draw(); // The host reads the records; the registers stay as they are.
			return;
		}
		auto       count  = multi ? body[4] : 1u;
		const auto stride = multi ? body[7] : uint32_t {indexed ? 20u : 16u};
		if (multi && (flags & (1u << 30u)) != 0u) {
			uint32_t stored = 0;
			if (!LibKernel::Memory::TryReadBacking(Address(body[5] & ~3u, body[6]), &stored, sizeof(stored))) {
				Count(Unreadable);
				return;
			}
			count = std::min(count, stored);
		}
		for (uint32_t i = 0; i < std::min(count, 64u); i++) {
			std::array<uint32_t, 5> record {};
			if (!LibKernel::Memory::TryReadBacking(
			        m_state->draw_args + body[0] + uint64_t {i} * stride, record.data(), indexed ? 20u : 16u)) {
				Count(Unreadable);
				return;
			}
			const auto patch = [&](uint32_t offset, uint32_t value) {
				if (offset != Pm4::SH_NOP) {
					SetRegister(offset, value);
				}
			};
			patch(vertex, indexed ? record[3] : record[2]);
			patch(instance, indexed ? record[4] : record[3]);
			patch(first, indexed ? record[2] : 0u);
			patch(ordinal, i);
			Draw();
		}
	}

	void Make(uint64_t address, ShaderType stage, const uint32_t* groups) {
		if (address == 0) {
			return;
		}
		auto&        g       = G();
		const auto   key     = ProgramKey(address, stage);
		ProgramInfo* program = nullptr;
		for (uint32_t probe = 0; probe < ProgramProbes; probe++) {
			auto&      slot  = g.programs[(ProgramHome(key) + probe) % ProgramSlots];
			const auto found = slot.key.load(std::memory_order_acquire);
			if (found == key) {
				program = slot.program.load(std::memory_order_acquire);
				break;
			}
			if (found == 0) {
				break;
			}
		}
		if (program == nullptr) {
			if (stage == ShaderType::Pixel || stage == ShaderType::Compute) {
				Count(Unpublished);
			}
			return;
		}
		if (program->needs_heap.load(std::memory_order_relaxed) ||
		    program->paused.load(std::memory_order_relaxed)) {
			return;
		}
		Key job_key;
		job_key.address = address;
		job_key.stage   = static_cast<uint32_t>(stage);
		job_key.count   = program->user_data_count;
		if (groups != nullptr) {
			job_key.has_groups = 1u;
			std::copy_n(groups, 3u, job_key.groups.begin());
		}
		uint32_t first = Pm4::SPI_SHADER_USER_DATA_GS_0, prefix = 0;
		switch (stage) {
			case ShaderType::Pixel: first = Pm4::SPI_SHADER_USER_DATA_PS_0; break;
			case ShaderType::Compute: first = Pm4::COMPUTE_USER_DATA_0; break;
			case ShaderType::Local: first = Pm4::SPI_SHADER_USER_DATA_HS_0; break;
			case ShaderType::TessellationControl:
				first  = Pm4::SPI_SHADER_USER_DATA_HS_0;
				prefix = Pm4::SPI_SHADER_USER_DATA_ADDR_LO_HS;
				break;
			case ShaderType::Mesh: prefix = Pm4::SPI_SHADER_USER_DATA_ADDR_LO_GS; break;
			default: break;
		}
		const auto& sh   = m_state->sh;
		const auto  base = HasPrefix(stage) ? 8u : 0u;
		if (job_key.count < base || job_key.count > MaxUserData ||
		    first + job_key.count - base > sh.size()) {
			return;
		}
		if (base != 0u && program->address_prefix) {
			job_key.user_data[0] = sh[prefix];
			job_key.user_data[1] = sh[prefix + 1u];
		}
		std::copy_n(sh.begin() + first, job_key.count - base, job_key.user_data.begin() + base);

		const auto hash = job_key.Hash();
		if (program->last_key == hash && program->last_sequence == m_item.sequence) {
			Count(Repeated); // The program still has this draw's tables from the one before.
			return;
		}
		auto* job = Allocate();
		if (job == nullptr) {
			Count(PoolEmpty);
			return;
		}
		program->last_key      = hash;
		program->last_sequence = m_item.sequence;
		job->program           = program;
		job->key               = job_key;
		job->hash              = hash;
		job->next.store(nullptr, std::memory_order_relaxed);
		if (m_last_job != nullptr) {
			m_last_job->next.store(job, std::memory_order_relaxed);
		}
		m_last_job = job;
		job->refs.store(2u, std::memory_order_relaxed);
		job->state.store(State::Queued, std::memory_order_release);
		Count(Made);
		m_batch.push_back(job);
		Insert(job);
		if (m_batch.size() >= BatchJobs) {
			Flush();
		}
	}

	void Insert(Job* job) {
		auto&    g      = G();
		JobSlot* target = nullptr;
		for (uint32_t probe = 0; probe < JobProbes; probe++) {
			auto& slot = g.slots[(job->hash + probe) % JobSlots];
			if (slot.job.load(std::memory_order_acquire) == nullptr) {
				target = &slot;
				break;
			}
			if (target == nullptr ||
			    slot.tag.load(std::memory_order_relaxed) < target->tag.load(std::memory_order_relaxed)) {
				target = &slot;
			}
		}
		Drop(*target);
		target->hash.store(job->hash, std::memory_order_relaxed);
		target->tag.store((m_item.sequence << 8u) | m_item.queue, std::memory_order_relaxed);
		target->job.store(job, std::memory_order_release);
	}

	static void Drop(JobSlot& slot) {
		if (auto* job = slot.job.exchange(nullptr, std::memory_order_acq_rel); job != nullptr) {
			auto expected = State::Queued;
			job->state.compare_exchange_strong(expected, State::Cancelled, std::memory_order_acq_rel);
			Release(job);
		}
	}

	Job* Allocate() {
		if (m_free.empty()) {
			auto& g = G();
			for (uint32_t attempt = 0; attempt < 2u && m_free.empty(); attempt++) {
				if (attempt == 1u) {
					if (m_swept) {
						break;
					}
					m_swept = true; // Once per submission.
					for (auto& slot: g.slots) {
						const auto tag = slot.tag.load(std::memory_order_relaxed);
						if (slot.job.load(std::memory_order_relaxed) != nullptr &&
						    (tag >> 8u) <= g.completed[tag & 0xffu].load(std::memory_order_relaxed)) {
							Drop(slot);
						}
					}
				}
				std::scoped_lock lock(g.free_mutex);
				const auto       count = std::min<size_t>(g.free.size(), 64u);
				m_free.assign(g.free.end() - static_cast<std::ptrdiff_t>(count), g.free.end());
				g.free.resize(g.free.size() - count);
			}
			if (m_free.empty() && g.pool.size() < MaxPoolSize) {
				for (uint32_t i = 0; i < 64u; i++) {
					m_free.push_back(g.pool.emplace_back(std::make_unique<Job>()).get());
				}
			}
			if (m_free.empty()) {
				return nullptr;
			}
		}
		auto* job = m_free.back();
		m_free.pop_back();
		return job;
	}

	void Flush() {
		if (m_batch.empty()) {
			return;
		}
		auto& g = G();
		{
			std::scoped_lock lock(g.jobs_mutex);
			g.jobs.insert(g.jobs.end(), m_batch.begin(), m_batch.end());
		}
		if (m_batch.size() > BatchJobs / 2) {
			g.jobs_ready.notify_all();
		} else {
			g.jobs_ready.notify_one();
		}
		m_batch.clear();
	}

	static constexpr uint32_t PgmPs = Pm4::SPI_SHADER_PGM_LO_PS;
	static constexpr uint32_t PgmEs = Pm4::SPI_SHADER_PGM_LO_ES;
	static constexpr uint32_t PgmHs = Pm4::SPI_SHADER_PGM_LO_HS;
	static constexpr uint32_t PgmLs = Pm4::SPI_SHADER_PGM_LO_LS;

	std::array<std::unique_ptr<Registers>, MaxQueues> m_registers {};
	std::array<Window, MaxDepth>                      m_windows {};
	std::vector<uint32_t>                             m_pairs;
	std::vector<Job*>                                 m_batch;
	std::vector<Job*>                                 m_free;
	Job*                                              m_last_job = nullptr;
	Item                                              m_item;
	Registers*                                        m_state   = nullptr;
	uint64_t                                          m_packets = 0;
	uint32_t                                          m_chains  = 0;
	bool                                              m_swept   = false;
	bool                                              m_behind  = false;
};

// ---------------------------------------------------------------------------------------------

void Start() {
	auto& g   = G();
	g.started = true;
	if (IR::GetSrtWalkerLoadHook() == nullptr) {
		// Walkers would load guest memory directly, which no other thread can redirect.
		LOGF("SrtAhead: off, KYTY_WALKER_HOOK=0\n");
		return;
	}
	g.pool.reserve(PoolSize);
	g.free.reserve(PoolSize);
	for (uint32_t i = 0; i < PoolSize; i++) {
		g.pool.push_back(std::make_unique<Job>());
		g.free.push_back(g.pool.back().get());
	}
	const auto workers = std::clamp(std::thread::hardware_concurrency() / 5u, 1u, 3u);
	g.threads.emplace_back([] { std::make_unique<Scanner>()->Run(); });
	for (uint32_t i = 0; i < workers; i++) {
		g.threads.emplace_back([] { std::make_unique<Worker>()->Run(); });
	}
	g.running.store(true, std::memory_order_release);
	LOGF("SrtAhead: preparing shader tables with %u workers\n", workers);
}

// Draws take the jobs in the order they were made: what the next one compares, and the head of the
// one after it. Another processor wrote both.
void PrefetchAfter(const Job& job) {
	if (!DrawFeatures::On(DrawFeatures::SrtPrefetch)) {
		return;
	}
	if (const auto* next = job.next.load(std::memory_order_relaxed); next != nullptr) {
		Prefetch(next->runs_at.load(std::memory_order_relaxed), 2);
		Prefetch(next->words_at.load(std::memory_order_relaxed), 4);
		if (const auto* after = next->next.load(std::memory_order_relaxed); after != nullptr) {
			Prefetch(after, (sizeof(Job) + 63u) / 64u);
		}
	}
}

bool Unchanged(const Job& job) {
	KYTY_HOST_SCOPE("prog.ahead-check");
	CountOwn(CheckedWords, job.words.size());
	return std::ranges::all_of(job.runs, [&](const Run& run) {
		return LibKernel::Memory::CompareWalkerWords(
		    run.address, std::span(job.words).subspan(run.first, run.count), run.table);
	});
}

// A program whose jobs mostly go to waste (its tables are written by the GPU, say) rests a while.
void Judge(ProgramInfo& info, bool good) {
	(good ? info.good : info.bad)++;
	if (info.good + info.bad < 256u) {
		return;
	}
	if (info.bad > info.good) {
		info.pause_left = 8192;
		info.paused.store(true, std::memory_order_relaxed);
	}
	info.good = info.bad = 0;
}

Key MakeKey(const ProgramInfo& info, const IR::SrtRuntime& runtime) {
	Key key;
	key.address = runtime.shader_base;
	key.stage   = static_cast<uint32_t>(info.stage);
	key.count   = static_cast<uint32_t>(runtime.user_data.size());
	std::ranges::copy(runtime.user_data, key.user_data.begin());
	if (!runtime.workgroup_counts.empty()) {
		key.has_groups = 1u;
		std::ranges::copy(runtime.workgroup_counts, key.groups.begin());
	}
	return key;
}

} // namespace

bool Enabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_SRT_AHEAD");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}

void Enqueued(uint64_t sequence, uint32_t queue, std::span<const uint32_t> commands, bool reset) {
	auto& g = G();
	if (!Enabled() || g.stopping.load(std::memory_order_relaxed)) {
		return;
	}
	if (!g.started) {
		Start();
	}
	if (!g.running.load(std::memory_order_relaxed) || (commands.empty() && !reset)) {
		return;
	}
	{
		std::scoped_lock lock(g.items_mutex);
		g.items.push_back({sequence, reinterpret_cast<uint64_t>(commands.data()), commands.size(), queue, reset});
	}
	g.items_ready.notify_one();
}

void Completed(uint64_t sequence, uint32_t queue) {
	if (Enabled() && queue < MaxQueues) {
		G().completed[queue].store(sequence, std::memory_order_relaxed);
	}
}

bool Adopt(ProgramInfo& info, const IR::SrtRuntime& runtime, IR::ResourceSnapshot& snapshot,
           IR::ResourceSpecialization& specialization) {
	auto& g = G();
	if (info.plan == nullptr || !g.running.load(std::memory_order_acquire) ||
	    runtime.user_data.size() > MaxUserData || runtime.workgroup_counts.size() > 3u) {
		return false;
	}
	CountOwn(Lookups);
	if (runtime.indirect_args_address != 0u) {
		Count(IndirectArgs);
		return false;
	}
	if (info.needs_heap.load(std::memory_order_relaxed)) {
		Count(NeedsHeap);
		return false;
	}
	if (info.pause_left != 0u) {
		if (--info.pause_left == 0u) {
			info.paused.store(false, std::memory_order_relaxed);
		}
		Count(Paused);
		return false;
	}
	const auto key  = MakeKey(info, runtime);
	const auto hash = key.Hash();
	Job*       job  = nullptr;
	for (uint32_t probe = 0; probe < JobProbes && job == nullptr; probe++) {
		auto& slot = g.slots[(hash + probe) % JobSlots];
		if (slot.job.load(std::memory_order_acquire) != nullptr &&
		    slot.hash.load(std::memory_order_relaxed) == hash) {
			// The scanner may have put another job there since, so look again once it is ours.
			job = slot.job.exchange(nullptr, std::memory_order_acq_rel);
			if (job != nullptr && !(job->key == key)) {
				Release(job);
				job = nullptr;
			}
		}
	}
	auto why = Missing;
	if (job != nullptr) {
		auto state = State::Queued;
		if (job->state.compare_exchange_strong(state, State::Cancelled, std::memory_order_acq_rel)) {
			why = LateQueued;
		} else if (state == State::Running) {
			why = LateRunning;
		} else if (job->program != &info) {
			why = OtherProgram;
		} else if (state != State::Done) {
			why = JobFailed;
			Judge(info, false);
		} else if (Unchanged(*job)) {
			std::swap(snapshot, job->snapshot);
			std::swap(specialization, job->specialization);
			if (info.attached != nullptr) {
				Release(info.attached);
			}
			info.attached = job;
			Judge(info, true);
			CountOwn(Adopted);
			PrefetchAfter(*job);
			return true;
		} else {
			why = Changed;
			Judge(info, false);
		}
		Release(job);
	}
	if (why != Changed && info.attached != nullptr && info.attached->hash == hash &&
	    info.attached->key == key && Unchanged(*info.attached)) {
		CountOwn(Reused);
		return true;
	}
	Count(why);
	return false;
}

uint64_t AttachedFingerprint(const ProgramInfo& info) {
	return info.attached != nullptr ? info.attached->fingerprint : 0;
}

void Detach(ProgramInfo& info) {
	if (info.attached != nullptr) {
		Release(std::exchange(info.attached, nullptr));
	}
}

void Publish(ProgramInfo& info, const IR::ResourcePlan& plan, const IR::SrtRuntime& runtime) {
	if (runtime.indirect_args_address != 0u || runtime.shader_base == 0u) {
		return;
	}
	if (info.plan == nullptr) {
		info.stage           = plan.stage;
		info.user_data_count = static_cast<uint32_t>(runtime.user_data.size());
		info.heap_present    = runtime.image_heap != nullptr;
		info.address_prefix  = HasPrefix(plan.stage) && runtime.user_data.size() >= 2u &&
		                      (runtime.user_data[0] | runtime.user_data[1]) != 0u;
		info.plan            = &plan;
	}
	// Variants of one shader share its address: the one drawn last without a job gets the next ones.
	const auto key = ProgramKey(runtime.shader_base, info.stage);
	for (uint32_t probe = 0; probe < ProgramProbes; probe++) {
		auto&      slot  = G().programs[(ProgramHome(key) + probe) % ProgramSlots];
		const auto found = slot.key.load(std::memory_order_relaxed);
		if (found == key || found == 0) {
			slot.program.store(&info, std::memory_order_release);
			slot.key.store(key, std::memory_order_release);
			return;
		}
	}
}

void Report(double seconds) {
	auto& g = G();
	if (!Enabled() || !g.running.load(std::memory_order_relaxed)) {
		return;
	}
	std::array<double, StatCount> rate {};
	for (uint32_t i = 0; i < StatCount; i++) {
		rate[i] = static_cast<double>(
		              g.stats[i].exchange(0, std::memory_order_relaxed) +
		              g_gpu_counts.values[i].exchange(0, std::memory_order_relaxed)) /
		          seconds;
	}
	const auto list = [&](uint32_t first, uint32_t last) {
		std::string text;
		for (uint32_t i = first; i <= last; i++) {
			if (rate[i] != 0.0) {
				text += fmt::format(" {}={:.0f}/s", kStatNames[i], rate[i]);
			}
		}
		return text;
	};
	size_t free = 0, waiting = 0;
	{
		std::scoped_lock lock(g.free_mutex);
		free = g.free.size();
	}
	{
		std::scoped_lock lock(g.jobs_mutex);
		waiting = g.jobs.size();
	}
	const auto used = rate[Adopted] + rate[Reused];
	LOGF("SrtAhead: served %.1f%% of tables |%s, words checked %.0f/s\n",
	     rate[Lookups] > 0.0 ? 100.0 * used / rate[Lookups] : 0.0, list(Lookups, Paused).c_str(),
	     rate[CheckedWords]);
	LOGF("SrtAhead: jobs%s | lists%s | workers %.1f ms/s, scanner %.1f ms/s, free %zu, waiting %zu\n",
	     list(Made, PoolEmpty).c_str(), list(Submissions, Malformed).c_str(), rate[WorkerNs] / 1e6,
	     rate[ScannerNs] / 1e6, free, waiting);
}

void Stop() {
	auto& g = G();
	if (g.stopping.exchange(true)) {
		return;
	}
	g.running.store(false, std::memory_order_release);
	{
		std::scoped_lock lock(g.items_mutex, g.jobs_mutex);
	}
	g.items_ready.notify_all();
	g.jobs_ready.notify_all();
	for (auto& thread: g.threads) {
		thread.join();
	}
	g.threads.clear();
}

} // namespace Libs::Graphics::SrtAhead
