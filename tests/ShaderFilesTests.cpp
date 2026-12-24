#include "graphics/host_gpu/renderer/shaderFiles.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace Libs::Graphics;
using Bytes = std::vector<uint8_t>;

void Check(bool value, const char* message) {
	if (!value) {
		std::fprintf(stderr, "ShaderFilesTests: failed: %s\n", message);
		std::abort();
	}
}

template <typename T>
void Put(Bytes& bytes, T value) {
	const auto at = bytes.size();
	bytes.resize(at + sizeof(value));
	std::memcpy(bytes.data() + at, &value, sizeof(value));
}
void PutString(Bytes& bytes, std::string_view text) {
	Put(bytes, static_cast<int32_t>(text.size() + 1));
	bytes.insert(bytes.end(), text.begin(), text.end());
	bytes.push_back(0);
}
void Append(Bytes& bytes, const Bytes& more) {
	bytes.insert(bytes.end(), more.begin(), more.end());
}

void TestLz4() {
	std::array<uint8_t, 12> out {};
	// Three literals, a match of eight that overlaps itself, one last literal.
	const Bytes good {0x34, 'a', 'b', 'c', 3, 0, 0x10, 'd'};
	Check(ShaderFiles::Lz4Decode(good, out), "a valid block was rejected");
	Check(std::string_view(reinterpret_cast<const char*>(out.data()), out.size()) == "abcabcabcabd",
	      "a valid block decoded wrong");
	Check(!ShaderFiles::Lz4Decode(std::span(good).first(5), out), "a truncated block was accepted");
	Check(!ShaderFiles::Lz4Decode(std::span(good).first(3), out), "missing literals were accepted");
	const Bytes far {0x34, 'a', 'b', 'c', 4, 0, 0x10, 'd'};
	Check(!ShaderFiles::Lz4Decode(far, out), "a match before the start was accepted");
	std::array<uint8_t, 11> small {};
	Check(!ShaderFiles::Lz4Decode(good, small), "a block larger than its buffer was accepted");
	std::array<uint8_t, 13> large {};
	Check(!ShaderFiles::Lz4Decode(good, large), "a block smaller than its buffer was accepted");
}

// A pixel shader with one shader register and four words of code.
Bytes MakeEntry(uint32_t code_word, uint32_t register_value, int64_t register_pointer = 0,
                uint8_t type = 1) {
	constexpr uint32_t HeaderSize = sizeof(Shader) + sizeof(ShaderRegister);
	Bytes              entry(5, 0xee);
	Bytes              header(HeaderSize);
	const auto         put = [&](size_t at, auto value) {
        std::memcpy(header.data() + at, &value, sizeof(value));
	};
	put(offsetof(Shader, file_header), uint32_t {0x34333231});
	put(offsetof(Shader, version), uint32_t {0x18});
	put(offsetof(Shader, sh_registers),
	    register_pointer != 0
	        ? register_pointer
	        : static_cast<int64_t>(sizeof(Shader) - offsetof(Shader, sh_registers)));
	put(offsetof(Shader, header_size), HeaderSize);
	put(offsetof(Shader, shader_size), uint32_t {16 + 0x30});
	put(offsetof(Shader, type), type);
	put(offsetof(Shader, num_sh_registers), uint8_t {1});
	put(sizeof(Shader), ShaderRegister {.offset = 0xb, .value = register_value});
	Append(entry, header);
	Append(entry, Bytes(3, 0xee));
	for (uint32_t i = 0; i < 4; i++) Put(entry, code_word + i);
	Bytes footer(0x30);
	std::memcpy(footer.data(), "barefoot", 8);
	Append(entry, footer);
	return entry;
}

void TestBinaries() {
	std::vector<ShaderFiles::Binary> binaries;
	Check(ShaderFiles::ParseBinaries(MakeEntry(100, 7), binaries) == 0 && binaries.size() == 1,
	      "a valid entry was rejected");
	const auto& shader = binaries[0].Header();
	Check(binaries[0].Type() == Prospero::ShaderBinaryType::kPs && shader.sh_registers[0].value == 7,
	      "the header was read wrong");
	Check(binaries[0].code.size() == 16 && binaries[0].code[0] == 100 && binaries[0].code[3] == 103,
	      "the code was read wrong");
	for (const auto pointer: {int64_t {1} << 40, int64_t {-4096}, int64_t {sizeof(Shader)}}) {
		Check(ShaderFiles::ParseBinaries(MakeEntry(100, 7, pointer), binaries) == 1 &&
		          binaries.size() == 1,
		      "a pointer outside the header was accepted");
	}
	auto       cut  = MakeEntry(100, 7);
	const auto full = cut.size();
	cut.resize(full - 1);
	Check(ShaderFiles::ParseBinaries(cut, binaries) == 1, "a cut entry was accepted");
	Check(ShaderFiles::ParseBinaries({}, binaries) == 1, "an empty entry was accepted");
}

// Each map lists the entries of its shaders.
Bytes MakeLibrary(const std::vector<Bytes>&                 entries,
                  const std::vector<std::vector<uint32_t>>& maps = {}) {
	Bytes library;
	Bytes code;
	Put(library, uint32_t {2});
	for (uint32_t i = 0; i < 2; i++) Put(library, int32_t {0});
	Put(library, static_cast<int32_t>(maps.size()));
	uint32_t indices = 0;
	for (const auto& map: maps) {
		Put(library, indices);
		Put(library, static_cast<uint32_t>(map.size()));
		Put(library, uint64_t {0});
		indices += static_cast<uint32_t>(map.size());
	}
	Put(library, static_cast<int32_t>(entries.size()));
	for (const auto& entry: entries) {
		Put(library, uint64_t {code.size()});
		Put(library, static_cast<uint32_t>(entry.size()));
		Put(library, static_cast<uint32_t>(entry.size()));
		Put(library, uint8_t {0});
		Append(code, entry);
	}
	Put(library, int32_t {0});
	Put(library, static_cast<int32_t>(indices));
	for (const auto& map: maps) {
		for (const auto entry: map) Put(library, entry);
	}
	Append(library, code);
	return library;
}

void TestLibrary() {
	std::vector<ShaderFiles::Binary> binaries;
	ShaderFiles::Stats               stats;
	// The second repeats the first; the third has other settings; the last is no shader.
	const auto library = MakeLibrary(
	    {MakeEntry(100, 7), MakeEntry(100, 7), MakeEntry(100, 8), MakeEntry(200, 7), Bytes(64)});
	Check(ShaderFiles::ReadLibrary(library, binaries, stats) == nullptr, "a library was rejected");
	Check(binaries.size() == 3 && stats.entries == 5 && stats.bad_entries == 1 &&
	          stats.binaries == 4 && stats.unique_code == 2,
	      "a library's shaders were counted wrong");
	Check(ShaderFiles::ReadLibrary(library, binaries, stats) == nullptr && binaries.size() == 3,
	      "a second library repeated the shaders of the first");
	Check(ShaderFiles::ReadLibrary(std::span(library).first(30), binaries, stats) != nullptr,
	      "a cut library was accepted");
}

void TestPairs() {
	const auto front = [](uint32_t code) { return MakeEntry(code, 7, 0, 4); };
	const auto back  = [](uint32_t code) { return MakeEntry(code, 7, 0, 6); };
	const auto read  = [](const Bytes& library, std::vector<ShaderFiles::Binary>& binaries,
                         ShaderFiles::Pairs& pairs) {
        ShaderFiles::Stats stats;
        Check(ShaderFiles::ReadLibrary(library, binaries, stats, &pairs) == nullptr,
              "a library with maps was rejected");
        for (const auto& pair: pairs.list) {
            Check(binaries[pair.front].Type() == Prospero::ShaderBinaryType::kGsFront &&
                      binaries[pair.back].Type() == Prospero::ShaderBinaryType::kGsBack,
                  "a pair has the wrong pieces");
        }
	};
	{
		// Few pieces: all go together, whatever the maps say.
		std::vector<ShaderFiles::Binary> binaries;
		ShaderFiles::Pairs               pairs;
		const auto library = MakeLibrary({front(100), MakeEntry(200, 7), back(300), front(400)},
		                                 {{0, 1, 2}, {3, 99}});
		read(library, binaries, pairs);
		Check(pairs.list.size() == 2, "a small library's pieces were not all paired");
		read(library, binaries, pairs);
		Check(pairs.list.size() == 2 && binaries.size() == 4, "a pair was listed twice");
	}
	{
		// Many pieces: only those of a map. The last map lies outside the indices.
		std::vector<ShaderFiles::Binary> binaries;
		ShaderFiles::Pairs               pairs;
		std::vector<Bytes>               entries;
		std::vector<std::vector<uint32_t>> maps;
		for (uint32_t i = 0; i < 20; i++) {
			entries.push_back(front(1000 + i * 10));
			entries.push_back(back(5000 + i * 10));
			maps.push_back({i * 2, i * 2 + 1});
		}
		auto       library = MakeLibrary(entries, maps);
		const auto first   = uint32_t {1000};
		std::memcpy(library.data() + 16 + 19 * 16, &first, sizeof(first));
		read(library, binaries, pairs);
		Check(pairs.list.size() == 19, "the maps' pieces were paired wrong");
		for (const auto& pair: pairs.list) {
			Check(binaries[pair.back].code[0] - binaries[pair.front].code[0] == 4000,
			      "pieces of different maps were paired");
		}
	}
}

Bytes MakePak(const Bytes& data, uint32_t flags) {
	Bytes pak(53);
	Append(pak, data);
	Bytes directory;
	Put(directory, int32_t {1});
	PutString(directory, "Content/");
	Put(directory, int32_t {2});
	PutString(directory, "Shaders.UShaderByteCode");
	Put(directory, int32_t {4});
	PutString(directory, "Other.uasset");
	Put(directory, int32_t {4});
	const auto directory_offset = pak.size();
	Append(pak, directory);
	Bytes index;
	PutString(index, "../../../");
	Put(index, int32_t {2});
	Put(index, uint64_t {0});
	Put(index, int32_t {0});
	Put(index, int32_t {1});
	Put(index, uint64_t {directory_offset});
	Put(index, uint64_t {directory.size()});
	Append(index, Bytes(20));
	Put(index, int32_t {16});
	Put(index, uint32_t {0});
	Put(index, flags);
	Put(index, uint32_t {0});
	Put(index, static_cast<uint32_t>(data.size()));
	const auto index_offset = pak.size();
	Append(pak, index);
	Append(pak, Bytes(16));
	Put(pak, uint8_t {0});
	Put(pak, uint32_t {0x5a6f12e1});
	Put(pak, uint32_t {11});
	Put(pak, uint64_t {index_offset});
	Put(pak, uint64_t {index.size()});
	Append(pak, Bytes(20 + 160));
	return pak;
}

const char* ReadPak(const Bytes& pak, std::vector<ShaderFiles::PakEntry>& entries) {
	return ShaderFiles::ReadPakIndex(
	    [&](uint64_t offset, void* data, uint64_t size) {
		    if (offset > pak.size() || size > pak.size() - offset) return false;
		    std::memcpy(data, pak.data() + offset, size);
		    return true;
	    },
	    pak.size(), ".ushaderbytecode", entries);
}

void TestPak() {
	std::vector<ShaderFiles::PakEntry> entries;
	const Bytes                        data(40, 0x5a);
	Check(ReadPak(MakePak(data, 0xc0000000u), entries) == nullptr && entries.size() == 1,
	      "a pak was rejected or its files matched wrong");
	Check(entries[0].name == "Content/Shaders.UShaderByteCode" && entries[0].offset == 53 &&
	          entries[0].size == data.size() && entries[0].compression == 0 && !entries[0].encrypted,
	      "a pak entry was read wrong");
	entries.clear();
	Check(ReadPak(MakePak(data, 0xc0000000u | 1u << 22u | 2u << 23u), entries) == nullptr &&
	          entries.size() == 1 && entries[0].compression == 2 && entries[0].encrypted,
	      "a pak entry's storage was read wrong");
	auto cut = MakePak(data, 0xc0000000u);
	cut.pop_back();
	Check(ReadPak(cut, entries) != nullptr, "a cut pak was accepted");
	Check(ReadPak(Bytes(100), entries) != nullptr, "a tiny pak was accepted");
}

} // namespace

int main() {
	TestLz4();
	TestBinaries();
	TestLibrary();
	TestPairs();
	TestPak();
	return 0;
}
