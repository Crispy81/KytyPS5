#include "common/flightRecorder.h"

#include "common/logging/log.h"
#include "common/threads.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>
#include <zstd.h>

namespace Common::FlightRecorder {

namespace {

// Read by diag/kdiag.py: keep both in step.
struct Record {
	uint64_t address  = 0;
	uint64_t size     = 0;
	uint64_t other    = 0;
	uint64_t hash     = 0;
	uint64_t work     = 0;
	uint64_t first    = 0; // Position among all events of the run.
	uint64_t last     = 0;
	uint32_t ms       = 0; // Since the recording started, of the first event.
	uint32_t last_ms  = 0;
	uint32_t frame    = 0;
	uint32_t info     = 0;
	uint32_t count    = 0;
	uint16_t thread   = 0; // As in the log.
	uint8_t  kind     = 0;
	uint8_t  dispatch = 0;
};
static_assert(sizeof(Record) == 80);

struct BlockHeader {
	uint32_t magic  = 0x544c464bu; // "KFLT"
	uint32_t type   = 0;           // 0 records, 1 text lines.
	uint32_t raw    = 0;
	uint32_t packed = 0;
};

constexpr size_t   ShardCount   = 32;
constexpr size_t   OpenSlots    = 1024;
constexpr uint32_t OpenMs       = 2000;
constexpr size_t   MaxShardHeld = 1u << 20u; // Records, when the disk cannot keep up.
constexpr size_t   MaxKinds     = 255;
// Past three quarters of the file's limit, merged events below this size are left out.
constexpr uint64_t LateMinSize = 0x10000;

struct alignas(64) Shard {
	std::mutex                    mutex;
	std::vector<Record>           done;
	std::array<Record, OpenSlots> open {}; // Free while count is 0.
	uint64_t                      lost = 0;
};

struct State {
	std::array<Shard, ShardCount>                     shards;
	std::array<std::atomic<const char*>, MaxKinds + 1> kinds {};
	std::mutex                                        text_mutex;
	std::string                                       text;
	std::unordered_set<uint64_t>                      paths;
	std::mutex                                        file_mutex;
	std::FILE*                                        file      = nullptr;
	uint64_t                                          written   = 0;
	uint64_t                                          max_bytes = 0;
	bool                                              full      = false;
	std::vector<Record>                               batch;
	std::vector<char>                                 packed;
	std::chrono::steady_clock::time_point             start = std::chrono::steady_clock::now();
};

std::atomic<bool>     g_running {false};
std::atomic<bool>     g_late {false};
std::atomic<uint64_t> g_position {0};
std::atomic<uint32_t> g_frame {0};
Memory                g_memory;
thread_local uint64_t t_work     = 0;
thread_local bool     t_dispatch = false;

State& GetState() {
	// Never destroyed: threads may still report while the process exits.
	static auto* const state = new State;
	return *state;
}

uint32_t NowMs(const State& state) {
	return static_cast<uint32_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
	                                 std::chrono::steady_clock::now() - state.start)
	                                 .count());
}

void AddText(State& state, std::string_view line) {
	std::scoped_lock lock {state.text_mutex};
	state.text += line;
	state.text += '\n';
}

uint8_t KindOf(State& state, const char* what) {
	const auto start = (reinterpret_cast<uintptr_t>(what) >> 3u) % MaxKinds;
	for (size_t i = 0; i < MaxKinds; i++) {
		const auto  id    = (start + i) % MaxKinds + 1;
		auto&       slot  = state.kinds[id];
		const char* known = slot.load(std::memory_order_acquire);
		if (known == nullptr && slot.compare_exchange_strong(known, what)) {
			AddText(state, "kind " + std::to_string(id) + " " + what);
			return static_cast<uint8_t>(id);
		}
		if (known == what) {
			return static_cast<uint8_t>(id);
		}
	}
	return 0;
}

constexpr uint64_t Mix(uint64_t value) noexcept {
	value ^= value >> 32u;
	value *= 0x9e3779b97f4a7c15ull;
	return value ^ (value >> 29u);
}

void Add(const char* what, uint64_t address, uint64_t size, uint64_t other, uint64_t hash,
         uint32_t info, bool alone) noexcept {
	auto& state = GetState();
	// A fault names one byte, and opens its page.
	if (size == 1) {
		address &= ~uint64_t {0xfff};
		size = 0x1000;
	}
	Record record;
	record.address  = address;
	record.size     = size;
	record.other    = other;
	record.hash     = hash;
	record.work     = t_work;
	record.info     = info;
	record.count    = 1;
	record.frame    = g_frame.load(std::memory_order_relaxed);
	record.dispatch = t_dispatch ? 1 : 0;
	record.kind     = KindOf(state, what);
	record.ms       = NowMs(state);
	record.last_ms  = record.ms;
	const auto thread = static_cast<uint32_t>(Common::Thread::GetThreadIdUnique());
	record.thread     = static_cast<uint16_t>(thread);

	auto&            shard = state.shards[thread % ShardCount];
	std::scoped_lock lock {shard.mutex};
	record.first = g_position.fetch_add(1, std::memory_order_relaxed);
	record.last  = record.first;
	const auto keep = [&shard](const Record& done) {
		if (shard.done.size() < MaxShardHeld) {
			shard.done.push_back(done);
		} else {
			shard.lost++;
		}
	};
	if (alone) {
		keep(record);
		return;
	}
	auto& slot = shard.open[Mix(address ^ (size << 20u) ^ (record.work * 3u) ^ record.kind) % OpenSlots];
	if (slot.count != 0 && slot.address == address && slot.size == size && slot.kind == record.kind &&
	    slot.work == record.work && slot.thread == record.thread) {
		slot.last    = record.last;
		slot.last_ms = record.last_ms;
		slot.other   = other;
		slot.hash    = hash;
		slot.info    = info;
		slot.count++;
		return;
	}
	if (slot.count != 0) {
		keep(slot);
	}
	slot = record;
}

// state.file_mutex is held.
void WriteBlock(State& state, uint32_t type, const void* data, size_t size) {
	if (size == 0 || state.file == nullptr) {
		return;
	}
	state.packed.resize(ZSTD_compressBound(size));
	const auto packed = ZSTD_compress(state.packed.data(), state.packed.size(), data, size, 1);
	if (ZSTD_isError(packed) != 0) {
		return;
	}
	BlockHeader header;
	header.type   = type;
	header.raw    = static_cast<uint32_t>(size);
	header.packed = static_cast<uint32_t>(packed);
	std::fwrite(&header, sizeof(header), 1, state.file);
	std::fwrite(state.packed.data(), 1, packed, state.file);
	state.written += sizeof(header) + packed;
}

void Write(State& state, bool all, bool crashing) {
	std::unique_lock file_lock {state.file_mutex, std::defer_lock};
	if (crashing) {
		if (!file_lock.try_lock()) {
			return;
		}
	} else {
		file_lock.lock();
	}
	const auto now  = NowMs(state);
	uint64_t   lost = 0;
	state.batch.clear();
	for (auto& shard: state.shards) {
		std::unique_lock lock {shard.mutex, std::defer_lock};
		if (crashing) {
			if (!lock.try_lock()) {
				continue;
			}
		} else {
			lock.lock();
		}
		state.batch.insert(state.batch.end(), shard.done.begin(), shard.done.end());
		shard.done.clear();
		for (auto& slot: shard.open) {
			if (slot.count != 0 && (all || now - slot.ms >= OpenMs)) {
				state.batch.push_back(slot);
				slot.count = 0;
			}
		}
		lost += std::exchange(shard.lost, 0);
	}
	std::string text;
	{
		std::unique_lock lock {state.text_mutex, std::defer_lock};
		if (crashing ? lock.try_lock() : (lock.lock(), true)) {
			text.swap(state.text);
		}
	}
	if (lost != 0) {
		text += "lost " + std::to_string(lost) + " records at " + std::to_string(now) + " ms\n";
	}
	if (state.full) {
		return;
	}
	WriteBlock(state, 1, text.data(), text.size());
	// Blocks of a size every reader can take whole.
	constexpr size_t BlockRecords = 1u << 18u;
	for (size_t first = 0; first < state.batch.size(); first += BlockRecords) {
		const auto count = std::min(BlockRecords, state.batch.size() - first);
		WriteBlock(state, 0, state.batch.data() + first, count * sizeof(Record));
	}
	if (state.written >= state.max_bytes / 4 * 3 && !g_late.exchange(true, std::memory_order_relaxed)) {
		static constexpr std::string_view Line = "late: small merged events left out from here\n";
		WriteBlock(state, 1, Line.data(), Line.size());
	}
	if (state.written >= state.max_bytes) {
		static constexpr std::string_view Line = "full\n";
		WriteBlock(state, 1, Line.data(), Line.size());
		state.full = true;
		g_running.store(false, std::memory_order_release);
		if (!crashing) {
			LOGF("Flight: _flight.bin reached its limit (KYTY_FLIGHT_MAX_MB), recording ended\n");
		}
	}
	if (state.file != nullptr) {
		std::fflush(state.file);
	}
}

} // namespace

bool Enabled() noexcept {
	return g_running.load(std::memory_order_relaxed);
}

void Start(const Memory& memory) {
	static std::atomic<bool> started {false};
	const char*              text = std::getenv("KYTY_FLIGHT");
	if (text == nullptr || *text == '\0' || *text == '0' || started.exchange(true)) {
		return;
	}
	auto& state = GetState();
	// A program started by LoadExec continues the file, like the log.
	state.file = std::fopen("_flight.bin", std::getenv(Log::RelaunchedVariable) != nullptr ? "ab" : "wb");
	if (state.file == nullptr) {
		LOGF("Flight: cannot create _flight.bin, nothing is recorded\n");
		return;
	}
	const char* limit = std::getenv("KYTY_FLIGHT_MAX_MB");
	state.max_bytes   = (limit != nullptr ? std::strtoull(limit, nullptr, 10) : 2048ull) << 20u;
	g_memory          = memory;
	AddText(state, "flight 1 record " + std::to_string(sizeof(Record)));
	// The log line's own time ties the recording's milliseconds to the log.
	LOGF("Flight: recording to _flight.bin, 0 ms is now\n");
	state.start = std::chrono::steady_clock::now();
	g_running.store(true, std::memory_order_release);
	std::thread([&state] {
		while (g_running.load(std::memory_order_acquire)) {
			std::this_thread::sleep_for(std::chrono::milliseconds(500));
			Write(state, false, false);
		}
	}).detach();
}

void Stop() {
	if (g_running.exchange(false, std::memory_order_acq_rel)) {
		Write(GetState(), true, false);
	}
}

void Note(const char* what, uint64_t address, uint64_t size, uint64_t other, uint64_t hash,
          uint32_t info) noexcept {
	if (Enabled() && (size >= LateMinSize || !g_late.load(std::memory_order_relaxed))) {
		Add(what, address, size, other, hash, info, false);
	}
}

void NoteOne(const char* what, uint64_t address, uint64_t size, uint64_t other, uint64_t hash,
             uint32_t info) noexcept {
	if (Enabled()) {
		Add(what, address, size, other, hash, info, true);
	}
}

void NoteFile(uint64_t address, uint64_t size, uint64_t offset, std::string_view path) noexcept {
	if (!Enabled() || size == 0) {
		return;
	}
	uint64_t id = 0xcbf29ce484222325ull;
	for (const auto letter: path) {
		id = (id ^ static_cast<uint8_t>(letter)) * 0x100000001b3ull;
	}
	id = (id ^ (id >> 32u)) & 0xffffffffull;
	auto& state = GetState();
	{
		std::scoped_lock lock {state.text_mutex};
		if (state.paths.insert(id).second) {
			state.text += "path " + std::to_string(id) + " ";
			state.text += path;
			state.text += '\n';
		}
	}
	Add("file-read", address, size, offset, HashMemory(address, size), static_cast<uint32_t>(id), true);
}

void SetWork(uint64_t shader, bool dispatch) noexcept {
	t_work     = shader;
	t_dispatch = dispatch;
}

bool InDispatch() noexcept {
	return t_dispatch;
}

uint64_t HashSample(const void* data, uint64_t size) noexcept {
	const auto*             bytes = static_cast<const uint8_t*>(data);
	std::array<uint64_t, 4> lanes {1, 2, 3, 4};
	std::array<uint64_t, 4> words {};
	uint64_t                any = 0;
	for (uint64_t at = 0; at < size; at += sizeof(words)) {
		if (size - at < sizeof(words)) {
			words = {};
		}
		std::memcpy(words.data(), bytes + at, std::min<uint64_t>(sizeof(words), size - at));
		for (size_t i = 0; i < lanes.size(); i++) {
			any |= words[i];
			lanes[i] = (lanes[i] ^ words[i]) * 0x9e3779b97f4a7c15ull;
			lanes[i] ^= lanes[i] >> 29u;
		}
	}
	if (any == 0) {
		return 1;
	}
	uint64_t hash = size;
	for (const auto lane: lanes) {
		hash = Mix(hash ^ lane);
	}
	return hash | 2u;
}

uint64_t HashBytes(const void* data, uint64_t size) noexcept {
	if (!Enabled() || size == 0) {
		return 0;
	}
	if (size <= SampleSize) {
		return HashSample(data, size);
	}
	static thread_local std::array<uint8_t, SampleSize> sample;
	for (uint64_t part = 0; part < PartCount; part++) {
		std::memcpy(sample.data() + part * PartSize,
		            static_cast<const uint8_t*>(data) + PartOffset(size, part), PartSize);
	}
	return HashSample(sample.data(), SampleSize);
}

uint64_t HashMemory(uint64_t address, uint64_t size) noexcept {
	if (!Enabled() || size == 0 || g_memory.read == nullptr) {
		return 0;
	}
	static thread_local std::array<uint8_t, SampleSize> sample;
	if (size <= SampleSize) {
		return g_memory.read(address, sample.data(), size) ? HashSample(sample.data(), size) : 0;
	}
	for (uint64_t part = 0; part < PartCount; part++) {
		if (!g_memory.read(address + PartOffset(size, part), sample.data() + part * PartSize,
		                   PartSize)) {
			return 0;
		}
	}
	return HashSample(sample.data(), SampleSize);
}

uint64_t Physical(uint64_t address) noexcept {
	return Enabled() && g_memory.physical != nullptr ? g_memory.physical(address) : UINT64_MAX;
}

uint64_t Letters(const char* text) noexcept {
	uint64_t letters = 0;
	for (uint32_t i = 0; text != nullptr && i < 8 && text[i] != '\0'; i++) {
		letters |= uint64_t {static_cast<uint8_t>(text[i])} << (i * 8u);
	}
	return letters;
}

void OnFlip() noexcept {
	const auto frame = g_frame.fetch_add(1, std::memory_order_relaxed) + 1;
	NoteOne("flip", 0, 0, frame);
}

void Flush(bool crashing) noexcept {
	if (Enabled()) {
		Write(GetState(), true, crashing);
	}
}

} // namespace Common::FlightRecorder
