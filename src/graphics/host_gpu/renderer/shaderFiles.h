#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHADERFILES_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHADERFILES_H_

#include "graphics/shader/shader.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <unordered_set>
#include <vector>

// Finds the shaders a game ships, without running it. Every size and offset comes from the game's
// files, so each is checked before use.
namespace Libs::Graphics::ShaderFiles {

// One shader as the game would hand it to AgcCreateShader.
struct Binary {
	std::vector<uint64_t> header; // The header with its pointers resolved, 8-byte aligned.
	std::vector<uint32_t> code;   // The binary with its literals and footer.
	uint64_t              code_hash     = 0; // As ShaderMapUserData computes it.
	uint64_t              settings_hash = 0; // Registers, semantics and user-data slots.

	[[nodiscard]] const Shader& Header() const {
		return *reinterpret_cast<const Shader*>(header.data());
	}
	[[nodiscard]] Prospero::ShaderBinaryType Type() const {
		return static_cast<Prospero::ShaderBinaryType>(Header().type);
	}
};

struct Stats {
	uint32_t                 libraries     = 0;
	uint64_t                 entries       = 0;
	uint64_t                 bad_entries   = 0; // Could not be unpacked, or without a shader.
	uint64_t                 bad_headers   = 0;
	uint64_t                 binaries      = 0;
	uint64_t                 unique_code   = 0;
	uint64_t                 packed_bytes  = 0;
	uint64_t                 unique_bytes  = 0;
	std::vector<std::string> notes;
};

// Geometry shaders come as a front and a back piece that the game fuses when it runs. Which belong
// together is in the library's shader maps; all pieces of a small library go with each other.
struct Pairs {
	struct Pair {
		uint32_t front = 0; // Of the binaries.
		uint32_t back  = 0;
	};
	std::vector<Pair>            list;
	std::unordered_set<uint64_t> seen;
};

// Reads size bytes at offset, or returns false.
using Reader = std::function<bool(uint64_t offset, void* data, uint64_t size)>;

struct PakEntry {
	std::string name;
	uint64_t    offset      = 0; // Of the entry's data, past its record header.
	uint64_t    size        = 0;
	uint32_t    compression = 0; // 0 stores the data as it is.
	bool        encrypted   = false;
};

// Decodes a raw LZ4 block that must fill `out` exactly.
bool Lz4Decode(std::span<const uint8_t> in, std::span<uint8_t> out);
// The files in an Unreal Engine pak (version 11) whose names end in `suffix`. Returns why not.
const char* ReadPakIndex(const Reader& read, uint64_t file_size, std::string_view suffix,
                         std::vector<PakEntry>& entries);
// Appends the shaders in one unpacked library entry. Returns how many headers were rejected.
uint32_t ParseBinaries(std::span<const uint8_t> entry, std::vector<Binary>& binaries);
// Appends the shaders of an Unreal Engine shader library not seen before. Returns why not.
const char* ReadLibrary(std::span<const uint8_t> library, std::vector<Binary>& binaries,
                        Stats& stats, Pairs* pairs = nullptr);

// Every different shader below `root`: one per code and settings.
std::vector<Binary> Scan(const std::filesystem::path& root, Stats& stats,
                         Pairs* pairs = nullptr);

} // namespace Libs::Graphics::ShaderFiles

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHADERFILES_H_
