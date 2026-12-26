#ifndef EMULATOR_SRC_COMMON_FLIGHTRECORDER_H_
#define EMULATOR_SRC_COMMON_FLIGHTRECORDER_H_

#include <cstdint>
#include <string_view>

// KYTY_FLIGHT=1: records, for the whole run, everything the emulator does to guest memory: file
// reads, copies, fills, shader and image writes, write-backs, CPU write faults, uploads, mappings,
// freed and evicted images, dropped draws. A background thread streams it to _flight.bin beside the
// log about twice a second, so a crash loses little. `kdiag history <run> <address>` lists what
// touched an address, in order; `kdiag copies <run>` lists copies whose target held other bytes
// when a texture first took them. No address has to be known beforehand, unlike KYTY_WATCH_ADDR
// and KYTY_PAGE_HISTORY. KYTY_FLIGHT_MAX_MB (default 2048) limits the file.
// Not seen: CPU writes to a page that is already open for writing (only its first write faults).
namespace Common::FlightRecorder {

[[nodiscard]] bool Enabled() noexcept;

struct Memory {
	// Reads guest memory without faulting; false when it is not mapped.
	bool (*read)(uint64_t address, void* data, uint64_t size) = nullptr;
	// Offset of the address in physical memory, UINT64_MAX when it has none.
	uint64_t (*physical)(uint64_t address) = nullptr;
};
// Starts recording (when switched on), and Stop ends it before guest memory goes away.
void Start(const Memory& memory);
void Stop();

// `what` has to be a string literal. Equal events within about two seconds share one record with
// the first and last position and a count; NoteOne records each by itself.
void Note(const char* what, uint64_t address, uint64_t size, uint64_t other = 0, uint64_t hash = 0,
          uint32_t info = 0) noexcept;
void NoteOne(const char* what, uint64_t address, uint64_t size, uint64_t other = 0,
             uint64_t hash = 0, uint32_t info = 0) noexcept;
// A file read into guest memory, with the file's name and the offset read.
void NoteFile(uint64_t address, uint64_t size, uint64_t offset, std::string_view path) noexcept;

// The shader the calling thread's next records belong to, and whether it is a dispatch.
void SetWork(uint64_t shader, bool dispatch = false) noexcept;
[[nodiscard]] bool InDispatch() noexcept;

// The bytes that stand for a range: all of a small one, else four parts of 4 KiB spread over it.
inline constexpr uint64_t PartSize   = 0x1000;
inline constexpr uint64_t PartCount  = 4;
inline constexpr uint64_t SampleSize = PartSize * PartCount;
[[nodiscard]] constexpr uint64_t SampledBytes(uint64_t size) noexcept {
	return size <= SampleSize ? size : SampleSize;
}
[[nodiscard]] constexpr uint64_t PartOffset(uint64_t size, uint64_t part) noexcept {
	return part + 1 == PartCount ? size - PartSize
	                             : (size / (PartCount - 1) * part) & ~(PartSize - 1);
}
// Hash of sampled bytes: 1 when they are all zero, never 0.
[[nodiscard]] uint64_t HashSample(const void* data, uint64_t size) noexcept;
// Hash of a range, sampled as above; 0 when it cannot be read or nothing is recorded.
[[nodiscard]] uint64_t HashBytes(const void* data, uint64_t size) noexcept;
[[nodiscard]] uint64_t HashMemory(uint64_t address, uint64_t size) noexcept;
[[nodiscard]] uint64_t Physical(uint64_t address) noexcept;

// The first eight letters of a short text, to pass as `other`.
[[nodiscard]] uint64_t Letters(const char* text) noexcept;

void OnFlip() noexcept;
// Writes what is held so far. Never waits for a lock when `crashing`.
void Flush(bool crashing = false) noexcept;

} // namespace Common::FlightRecorder

#endif // EMULATOR_SRC_COMMON_FLIGHTRECORDER_H_
