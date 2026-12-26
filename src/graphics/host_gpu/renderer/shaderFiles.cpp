#include "graphics/host_gpu/renderer/shaderFiles.h"

#include "common/alignment.h"
#include "common/file.h"
#include "common/parallelFor.h"
#include "common/stringUtils.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <fmt/format.h>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <xxhash.h>

namespace Libs::Graphics::ShaderFiles {

namespace {

static_assert(offsetof(Shader, user_data) == 8 && offsetof(Shader, cx_registers) == 24 &&
              offsetof(Shader, output_semantics) == 56 && offsetof(Shader, shader_size) == 68 &&
              offsetof(Shader, type) == 90 && offsetof(Shader, num_sh_registers) == 92);

constexpr uint32_t HeaderMagic   = 0x34333231u;
constexpr uint32_t HeaderVersion = 0x18u;
constexpr uint32_t FooterSize    = 0x30u;
constexpr uint32_t PakMagic      = 0x5a6f12e1u;
constexpr uint32_t PakFooterSize = 221u;
// The copy of its index record that precedes an uncompressed entry's data.
constexpr uint64_t PakRecordSize = 53u;
constexpr uint64_t MaxIndexSize  = 1ull << 30u;
constexpr uint64_t MaxEntrySize  = 1ull << 26u;
// More pieces than this in one map or library do not all belong together.
constexpr size_t   MaxPairs      = 256u;

// Reads values in order; once one does not fit, every later read gives zero and ok stays false.
struct Cursor {
	std::span<const uint8_t> data;
	uint64_t                 at = 0;
	bool                     ok = true;

	template <typename T>
	T Get() {
		T value {};
		if (const auto bytes = Take(sizeof(T)); !bytes.empty()) {
			std::memcpy(&value, bytes.data(), sizeof(T));
		}
		return value;
	}
	std::span<const uint8_t> Take(uint64_t size) {
		if (!ok || size > data.size() - at) {
			ok = false;
			return {};
		}
		const auto bytes = data.subspan(at, size);
		at += size;
		return bytes;
	}
	// A negative count is a string of 16-bit characters. Those above ASCII become '?'.
	std::string String() {
		const auto count = Get<int32_t>();
		const bool wide  = count < 0;
		const auto size  = wide ? -static_cast<int64_t>(count) : static_cast<int64_t>(count);
		const auto bytes = Take(static_cast<uint64_t>(size) * (wide ? 2u : 1u));
		std::string text;
		for (size_t i = 0; i + (wide ? 2u : 1u) < bytes.size(); i += wide ? 2u : 1u) {
			const bool plain = !wide || bytes[i + 1] == 0;
			text.push_back(plain ? static_cast<char>(bytes[i]) : '?');
		}
		return text;
	}
};

// The bytes the emulator hashes and translates (ShaderProgramSize in shader.cpp).
uint32_t ProgramSize(std::span<const uint32_t> code) {
	const auto size = static_cast<uint32_t>(code.size_bytes());
	if (size < FooterSize) return size;
	const auto* footer = code.data() + (size - FooterSize) / 4u;
	const auto  end    = Common::AlignUp(uint64_t {footer[5]}, 16) + footer[6];
	if (std::memcmp(footer, "barefoot", 8) != 0 || footer[4] != 1 || footer[5] == 0 ||
	    end % 4 != 0 || end > size - FooterSize) {
		return size;
	}
	return static_cast<uint32_t>(end);
}

std::vector<uint64_t> FindAll(std::span<const uint8_t> data, std::string_view text) {
	std::vector<uint64_t> found;
	const std::string_view all(reinterpret_cast<const char*>(data.data()), data.size());
	for (auto at = all.find(text); at != std::string_view::npos; at = all.find(text, at + 1)) {
		found.push_back(at);
	}
	return found;
}

// Turns the self-relative pointer stored at `field` of the header copy into an address, if the
// `size` bytes it names are inside the copy. A null pointer stays null.
bool Resolve(std::vector<uint64_t>& header, uint64_t bytes, uint64_t field, uint64_t size,
             uint64_t alignment) {
	auto* const base = reinterpret_cast<uint8_t*>(header.data());
	if (field % 8u != 0 || field > bytes || bytes - field < 8u) return false;
	int64_t relative = 0;
	std::memcpy(&relative, base + field, sizeof(relative));
	if (relative == 0) return true;
	const auto limit = static_cast<int64_t>(bytes);
	if (relative < -limit || relative > limit) return false;
	const auto target = static_cast<int64_t>(field) + relative;
	if (target < 0 || target > limit || size > static_cast<uint64_t>(limit - target) ||
	    static_cast<uint64_t>(target) % alignment != 0) {
		return false;
	}
	const auto address = reinterpret_cast<uint64_t>(base + target);
	std::memcpy(base + field, &address, sizeof(address));
	return true;
}

bool ResolveHeader(std::vector<uint64_t>& header, uint64_t bytes) {
	const auto& shader = *reinterpret_cast<const Shader*>(header.data());
	const auto  resolve = [&](uint64_t field, uint64_t size, uint64_t alignment) {
		return Resolve(header, bytes, field, size, alignment);
	};
	if (!resolve(offsetof(Shader, user_data), sizeof(ShaderUserData), 8) ||
	    !resolve(offsetof(Shader, cx_registers),
	             sizeof(ShaderRegister) * shader.num_cx_registers, 4) ||
	    !resolve(offsetof(Shader, sh_registers),
	             sizeof(ShaderRegister) * shader.num_sh_registers, 4) ||
	    !resolve(offsetof(Shader, specials), sizeof(ShaderSpecialRegs), 4) ||
	    !resolve(offsetof(Shader, input_semantics),
	             sizeof(ShaderSemantic) * uint64_t {shader.num_input_semantics}, 4) ||
	    !resolve(offsetof(Shader, output_semantics),
	             sizeof(ShaderSemantic) * uint64_t {shader.num_output_semantics}, 4)) {
		return false;
	}
	if ((shader.num_cx_registers != 0 && shader.cx_registers == nullptr) ||
	    (shader.num_sh_registers != 0 && shader.sh_registers == nullptr) ||
	    (shader.num_input_semantics != 0 && shader.input_semantics == nullptr)) {
		return false;
	}
	if (shader.user_data == nullptr) return true;
	const auto& user = *shader.user_data;
	const auto  base = static_cast<uint64_t>(reinterpret_cast<const uint8_t*>(&user) -
	                                         reinterpret_cast<const uint8_t*>(header.data()));
	if (!resolve(base + offsetof(ShaderUserData, direct_resource_offset),
	             sizeof(uint16_t) * uint64_t {user.direct_resource_count}, 2)) {
		return false;
	}
	for (uint32_t i = 0; i < 4u; i++) {
		if (!resolve(base + offsetof(ShaderUserData, sharp_resource_offset) + 8u * i,
		             sizeof(ShaderSharp) * uint64_t {user.sharp_resource_count[i]}, 2)) {
			return false;
		}
	}
	return true;
}

uint64_t SettingsHash(const Shader& shader) {
	std::vector<uint8_t> bytes;
	const auto           add = [&](const void* data, uint64_t size) {
        const auto* first = static_cast<const uint8_t*>(data);
        const auto  old   = bytes.size();
        bytes.resize(old + sizeof(size) + (data != nullptr ? size : 0));
        std::memcpy(bytes.data() + old, &size, sizeof(size));
        if (data != nullptr && size != 0) {
			std::memcpy(bytes.data() + old + sizeof(size), first, size);
		}
	};
	const uint32_t scalars[] = {shader.type, shader.scratch_size_dw_per_thread};
	add(scalars, sizeof(scalars));
	add(shader.cx_registers, sizeof(ShaderRegister) * shader.num_cx_registers);
	add(shader.sh_registers, sizeof(ShaderRegister) * shader.num_sh_registers);
	add(shader.specials, sizeof(ShaderSpecialRegs));
	add(shader.input_semantics, sizeof(ShaderSemantic) * uint64_t {shader.num_input_semantics});
	add(shader.output_semantics, sizeof(ShaderSemantic) * uint64_t {shader.num_output_semantics});
	if (shader.user_data != nullptr) {
		add(shader.user_data->direct_resource_offset,
		    sizeof(uint16_t) * uint64_t {shader.user_data->direct_resource_count});
	}
	return XXH3_64bits(bytes.data(), bytes.size());
}

// Seeks before each read: entries are far apart.
bool ReadFile(Common::File& file, uint64_t offset, void* data, uint64_t size) {
	constexpr uint64_t Chunk = 64ull << 20u;
	if (!file.Seek(offset)) return false;
	auto* out = static_cast<uint8_t*>(data);
	while (size != 0) {
		const auto part = static_cast<uint32_t>(std::min(size, Chunk));
		uint32_t   read = 0;
		file.Read(out, part, &read);
		if (read != part) return false;
		out += part;
		size -= part;
	}
	return true;
}

void ListFiles(const std::filesystem::path& folder, uint32_t depth,
               std::vector<std::filesystem::path>& files) {
	if (depth > 16u) return;
	for (const auto& entry: Common::File::GetDirEntries(folder)) {
		if (entry.name.empty() || entry.name == "." || entry.name == "..") continue;
		const auto path = folder / entry.name;
		if (entry.is_file) {
			files.push_back(path);
		} else {
			ListFiles(path, depth + 1u, files);
		}
	}
}

bool EndsWith(std::string_view text, std::string_view suffix) {
	if (text.size() < suffix.size()) return false;
	return std::ranges::equal(text.substr(text.size() - suffix.size()), suffix, [](char a, char b) {
		return (a >= 'A' && a <= 'Z' ? static_cast<char>(a + 32) : a) == b;
	});
}

} // namespace

bool Lz4Decode(std::span<const uint8_t> in, std::span<uint8_t> out) {
	size_t     from = 0;
	size_t     to   = 0;
	const auto length = [&](size_t start) -> size_t {
		if (start != 15u) return start;
		uint8_t more = 255;
		while (more == 255u) {
			if (from >= in.size() || start > out.size()) return SIZE_MAX;
			more = in[from++];
			start += more;
		}
		return start;
	};
	while (from < in.size()) {
		const auto token    = in[from++];
		const auto literals = length(token >> 4u);
		if (literals > in.size() - from || literals > out.size() - to) return false;
		if (literals != 0) std::memcpy(out.data() + to, in.data() + from, literals);
		from += literals;
		to += literals;
		if (from == in.size()) break; // The last sequence has only literals.
		if (in.size() - from < 2u) return false;
		const size_t offset = in[from] | (size_t {in[from + 1]} << 8u);
		from += 2u;
		const auto extra = length(token & 15u);
		if (offset == 0 || offset > to || extra == SIZE_MAX || out.size() - to < 4u ||
		    extra > out.size() - to - 4u) {
			return false;
		}
		// The copy may overlap what it writes.
		for (size_t i = 0; i < extra + 4u; i++, to++) {
			out[to] = out[to - offset];
		}
	}
	return to == out.size();
}

const char* ReadPakIndex(const Reader& read, uint64_t file_size, std::string_view suffix,
                         std::vector<PakEntry>& entries) {
	std::vector<uint8_t> footer(PakFooterSize);
	if (file_size < PakFooterSize ||
	    !read(file_size - PakFooterSize, footer.data(), footer.size())) {
		return "too small";
	}
	Cursor     tail {.data = footer, .at = 16};
	const auto index_encrypted = tail.Get<uint8_t>();
	const auto magic           = tail.Get<uint32_t>();
	const auto version         = tail.Get<uint32_t>();
	const auto index_offset    = tail.Get<uint64_t>();
	const auto index_size      = tail.Get<uint64_t>();
	if (magic != PakMagic) return "not a version 11 pak";
	if (version != 11u) return "unsupported pak version";
	if (index_encrypted != 0) return "encrypted index";
	const auto load = [&](uint64_t offset, uint64_t size, std::vector<uint8_t>& data) {
		if (size > MaxIndexSize || offset > file_size || size > file_size - offset) return false;
		data.resize(size);
		return read(offset, data.data(), size);
	};
	std::vector<uint8_t> index_bytes;
	if (!load(index_offset, index_size, index_bytes)) return "unreadable index";
	Cursor index {.data = index_bytes};
	(void)index.String();       // Mount point.
	(void)index.Get<int32_t>(); // Entry count.
	(void)index.Get<uint64_t>(); // Path hash seed.
	if (index.Get<int32_t>() != 0) (void)index.Take(36);
	if (index.Get<int32_t>() == 0) return "no directory index";
	const auto directory_offset = index.Get<uint64_t>();
	const auto directory_size   = index.Get<uint64_t>();
	(void)index.Take(20);
	const auto encoded_size = index.Get<int32_t>();
	const auto encoded = index.Take(encoded_size < 0 ? UINT64_MAX : uint64_t(encoded_size));
	if (!index.ok) return "damaged index";
	std::vector<uint8_t> directory_bytes;
	if (!load(directory_offset, directory_size, directory_bytes)) return "unreadable directory";

	Cursor     directory {.data = directory_bytes};
	const auto folders = directory.Get<int32_t>();
	for (int32_t i = 0; i < folders && directory.ok; i++) {
		const auto folder = directory.String();
		const auto files  = directory.Get<int32_t>();
		for (int32_t j = 0; j < files && directory.ok; j++) {
			auto       name = folder + directory.String();
			const auto at   = directory.Get<int32_t>();
			if (!directory.ok || !EndsWith(name, suffix)) continue;
			if (at < 0 || static_cast<uint64_t>(at) > encoded.size()) return "damaged entry";
			Cursor     record {.data = encoded, .at = static_cast<uint64_t>(at)};
			const auto flags = record.Get<uint32_t>();
			if ((flags & 0x3fu) == 0x3fu) (void)record.Get<uint32_t>();
			const auto value = [&](uint32_t bit) {
				return (flags >> bit & 1u) != 0 ? uint64_t {record.Get<uint32_t>()}
				                                : record.Get<uint64_t>();
			};
			PakEntry entry {.name = std::move(name)};
			entry.offset      = value(31);
			entry.size        = value(30);
			entry.compression = flags >> 23u & 0x3fu;
			entry.encrypted   = (flags >> 22u & 1u) != 0;
			if (!record.ok || entry.offset > file_size - PakRecordSize ||
			    entry.size > file_size - PakRecordSize - entry.offset) {
				return "damaged entry";
			}
			entry.offset += PakRecordSize;
			entries.push_back(std::move(entry));
		}
	}
	return directory.ok ? nullptr : "damaged directory";
}

uint32_t ParseBinaries(std::span<const uint8_t> entry, std::vector<Binary>& binaries) {
	const auto footers = FindAll(entry, "barefoot");
	std::vector<uint64_t> headers;
	for (const auto at: FindAll(entry, "1234")) {
		uint32_t version = 0;
		if (entry.size() - at < sizeof(Shader)) continue;
		std::memcpy(&version, entry.data() + at + 4, sizeof(version));
		if (version == HeaderVersion) headers.push_back(at);
	}
	// Code that happens to hold either text leaves no way to pair them.
	if (headers.empty() || headers.size() != footers.size()) return 1;
	uint32_t rejected = 0;
	for (size_t i = 0; i < headers.size(); i++) {
		uint32_t header_size = 0;
		uint32_t shader_size = 0;
		std::memcpy(&header_size, entry.data() + headers[i] + offsetof(Shader, header_size), 4);
		std::memcpy(&shader_size, entry.data() + headers[i] + offsetof(Shader, shader_size), 4);
		const auto code_end = footers[i] + FooterSize;
		if (header_size < sizeof(Shader) || header_size > entry.size() - headers[i] ||
		    shader_size < FooterSize || shader_size % 4u != 0 || code_end > entry.size() ||
		    shader_size > code_end) {
			rejected++;
			continue;
		}
		Binary binary;
		binary.header.resize((uint64_t {header_size} + 7u) / 8u);
		std::memcpy(binary.header.data(), entry.data() + headers[i], header_size);
		if (!ResolveHeader(binary.header, header_size)) {
			rejected++;
			continue;
		}
		binary.code.resize(shader_size / 4u);
		std::memcpy(binary.code.data(), entry.data() + code_end - shader_size, shader_size);
		binary.code_hash     = XXH3_64bits(binary.code.data(), ProgramSize(binary.code));
		binary.settings_hash = SettingsHash(binary.Header());
		binaries.push_back(std::move(binary));
	}
	return rejected;
}

// Pairs every front piece in `pieces` with every back piece, unless there are too many.
static void AddPairs(std::vector<uint32_t>& pieces, const std::vector<Binary>& binaries,
                     Pairs& pairs) {
	std::ranges::sort(pieces);
	pieces.erase(std::unique(pieces.begin(), pieces.end()), pieces.end());
	std::vector<uint32_t> fronts;
	std::vector<uint32_t> backs;
	for (const auto piece: pieces) {
		const bool front = binaries[piece].Type() == Prospero::ShaderBinaryType::kGsFront;
		(front ? fronts : backs).push_back(piece);
		if (fronts.size() * backs.size() > MaxPairs) return;
	}
	for (const auto front: fronts) {
		for (const auto back: backs) {
			if (pairs.seen.insert(uint64_t {front} << 32u | back).second) {
				pairs.list.push_back({.front = front, .back = back});
			}
		}
	}
}

const char* ReadLibrary(std::span<const uint8_t> library, std::vector<Binary>& binaries,
                        Stats& stats, Pairs* pairs) {
#pragma pack(push, 1)
	struct CodeEntry {
		uint64_t offset;
		uint32_t size;
		uint32_t unpacked;
		uint8_t  frequency;
	};
#pragma pack(pop)
	static_assert(sizeof(CodeEntry) == 17);
	struct MapEntry {
		uint32_t first; // Of the shader indices.
		uint32_t count;
		uint32_t first_preload;
		uint32_t preloads;
	};
	Cursor cursor {.data = library};
	if (cursor.Get<uint32_t>() != 2u) return "unsupported shader library version";
	// Hashes of maps and of shaders, maps, shaders, preloads, shader indices.
	constexpr uint32_t                                          item_sizes[] = {20, 20, 16, 17, 16, 4};
	std::array<std::span<const uint8_t>, std::size(item_sizes)> items;
	for (uint32_t i = 0; i < std::size(item_sizes); i++) {
		const auto count = cursor.Get<int32_t>();
		items[i] = cursor.Take(count < 0 ? UINT64_MAX : uint64_t(count) * item_sizes[i]);
	}
	if (!cursor.ok) return "damaged shader library";
	const auto maps    = items[2];
	const auto entries = items[3];
	const auto indices = items[5];
	const auto code  = library.subspan(cursor.at);
	const auto count = entries.size() / sizeof(CodeEntry);

	std::mutex                             mutex;
	std::unordered_map<uint64_t, uint32_t> seen; // By code and settings: the binary.
	std::unordered_set<uint64_t>           codes;
	std::vector<std::vector<uint32_t>>     pieces(count); // The geometry pieces of each entry.
	const auto                             key = [](const Binary& binary) {
        const uint64_t both[] = {binary.code_hash, binary.settings_hash};
        return XXH3_64bits(both, sizeof(both));
	};
	for (size_t i = 0; i < binaries.size(); i++) {
		seen.emplace(key(binaries[i]), static_cast<uint32_t>(i));
		codes.insert(binaries[i].code_hash);
	}
	Common::ParallelFor(count, [&](size_t i) {
		CodeEntry item {};
		std::memcpy(&item, entries.data() + i * sizeof(item), sizeof(item));
		std::vector<Binary>  found;
		uint32_t             rejected = 0;
		bool                 unpacked = false;
		std::vector<uint8_t> bytes;
		if (item.offset <= code.size() && item.size <= code.size() - item.offset &&
		    item.unpacked <= MaxEntrySize) {
			const auto packed = code.subspan(item.offset, item.size);
			if (item.size == item.unpacked) {
				bytes.assign(packed.begin(), packed.end());
				unpacked = true;
			} else {
				bytes.resize(item.unpacked);
				unpacked = Lz4Decode(packed, bytes);
			}
		}
		if (unpacked) rejected = ParseBinaries(bytes, found);
		std::scoped_lock lock(mutex);
		stats.entries++;
		stats.packed_bytes += item.size;
		if (!unpacked || found.empty()) stats.bad_entries++;
		stats.bad_headers += rejected;
		stats.binaries += found.size();
		for (auto& binary: found) {
			const auto [at, added] =
			    seen.emplace(key(binary), static_cast<uint32_t>(binaries.size()));
			if (binary.Type() == Prospero::ShaderBinaryType::kGsFront ||
			    binary.Type() == Prospero::ShaderBinaryType::kGsBack) {
				pieces[i].push_back(at->second);
			}
			if (!added) continue;
			codes.insert(binary.code_hash);
			stats.unique_bytes += binary.code.size() * 4u;
			binaries.push_back(std::move(binary));
		}
	});
	if (pairs != nullptr) {
		std::vector<uint32_t> together;
		for (size_t m = 0; m < maps.size() / sizeof(MapEntry); m++) {
			MapEntry map {};
			std::memcpy(&map, maps.data() + m * sizeof(map), sizeof(map));
			const auto available = indices.size() / sizeof(uint32_t);
			if (map.first > available || map.count > available - map.first) continue;
			together.clear();
			for (uint32_t i = 0; i < map.count; i++) {
				uint32_t entry = 0;
				std::memcpy(&entry, indices.data() + (size_t {map.first} + i) * sizeof(entry),
				            sizeof(entry));
				if (entry < count) {
					together.insert(together.end(), pieces[entry].begin(), pieces[entry].end());
				}
			}
			AddPairs(together, binaries, *pairs);
		}
		together.clear();
		for (const auto& entry: pieces) together.insert(together.end(), entry.begin(), entry.end());
		AddPairs(together, binaries, *pairs);
	}
	stats.libraries++;
	stats.unique_code = codes.size();
	return nullptr;
}

std::vector<Binary> Scan(const std::filesystem::path& root, Stats& stats, Pairs* pairs) {
	constexpr std::string_view         Suffix = ".ushaderbytecode";
	std::vector<Binary>                binaries;
	std::vector<std::filesystem::path> files;
	ListFiles(root, 0, files);
	const auto add_library = [&](Common::File& file, uint64_t offset, uint64_t size,
	                             const std::string& name) {
		std::vector<uint8_t> bytes(size);
		const char*          error = ReadFile(file, offset, bytes.data(), size)
		                                 ? ReadLibrary(bytes, binaries, stats, pairs)
		                                 : "unreadable";
		stats.notes.push_back(fmt::format("{}: {} MB{}{}", name, size >> 20u,
		                                  error != nullptr ? ", " : "",
		                                  error != nullptr ? error : ""));
	};
	for (const auto& path: files) {
		const auto name    = Common::PathToString(path);
		const bool library = EndsWith(name, Suffix);
		if (!library && !EndsWith(name, ".pak")) continue;
		Common::File file(path, Common::File::Mode::Read);
		if (file.IsInvalid()) {
			stats.notes.push_back(name + ": cannot be opened");
			continue;
		}
		const auto size = file.Size();
		if (library) {
			add_library(file, 0, size, name);
			continue;
		}
		std::vector<PakEntry> entries;
		const auto*           error = ReadPakIndex(
            [&](uint64_t offset, void* data, uint64_t bytes) {
                return ReadFile(file, offset, data, bytes);
            },
            size, Suffix, entries);
		if (error != nullptr) stats.notes.push_back(name + ": " + error);
		for (const auto& entry: entries) {
			if (entry.encrypted || entry.compression != 0) {
				stats.notes.push_back(entry.name + (entry.encrypted ? ": encrypted" : ": compressed"));
				continue;
			}
			add_library(file, entry.offset, entry.size, entry.name);
		}
	}
	return binaries;
}

} // namespace Libs::Graphics::ShaderFiles
