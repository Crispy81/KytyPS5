#ifndef KYTY_LOADER_CHEAT_WRITES_H_
#define KYTY_LOADER_CHEAT_WRITES_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace Loader::GamePatch {

struct Write {
	uint64_t             source_address = 0;
	uint64_t             target_address = 0;
	std::vector<uint8_t> off;
	std::vector<uint8_t> on;
	bool                 in_base = false; // It edits code that the cheat's base adds.

	bool operator==(const Write& other) const {
		return source_address == other.source_address && off == other.off && on == other.on;
	}
};

// One cheat. Writes inside the matched module switch between their off and on bytes; writes
// outside it fill code caves, which stay in place while the cheat is off.
struct Mod {
	std::string        name;
	std::string        process; // The executable it is for; the file's own by default.
	std::string        base;    // The cheat whose added code this one edits, if any.
	bool               enabled = false;
	bool               usable  = true; // False when its bytes no longer match the game.
	std::vector<Write> writes;
};

inline bool IsZero(const std::vector<uint8_t>& bytes) {
	return std::all_of(bytes.begin(), bytes.end(), [](uint8_t byte) { return byte == 0; });
}

// Cheat files describe a code cave either with zero off bytes or with the same bytes for on and
// off. Neither says what the module holds, so neither can be matched against it.
inline bool IsCaveWrite(const Write& write) {
	return IsZero(write.off) || write.off == write.on;
}

// True when `write` replaces bytes that `cave` puts there.
inline bool EditsCave(const Write& write, const Write& cave) {
	if (IsCaveWrite(write) || !IsCaveWrite(cave) || write.source_address < cave.source_address) {
		return false;
	}
	const auto offset = write.source_address - cave.source_address;
	return offset <= cave.on.size() && write.off.size() <= cave.on.size() - offset &&
	       std::equal(write.off.begin(), write.off.end(),
	                  cave.on.begin() + static_cast<std::ptrdiff_t>(offset));
}

// A "master code" cheat adds code to the game, and others only edit that code. The bytes those
// expect are in the base cheat, not in the game, so they are matched against the base.
inline void FindBases(std::vector<Mod>* mods) {
	for (auto& mod: *mods) {
		mod.base.clear();
		for (auto& write: mod.writes) {
			write.in_base = false;
			for (const auto& base: *mods) {
				if (&base == &mod || base.name == mod.name || base.process != mod.process ||
				    (!mod.base.empty() && base.name != mod.base)) {
					continue;
				}
				if (std::any_of(base.writes.begin(), base.writes.end(),
				                [&](const Write& cave) { return EditsCave(write, cave); })) {
					write.in_base = true;
					mod.base      = base.name;
					break;
				}
			}
		}
	}
}

// True for code that the cheat adds in unused space and jumps to from its other writes. It can
// stay while the cheat is off; clearing it could pull it from under a thread running it.
inline bool IsJumpTarget(const Mod& mod, const Write& cave) {
	if (!IsZero(cave.off)) {
		return false;
	}
	for (const auto& write: mod.writes) {
		if (&write == &cave) {
			continue;
		}
		const auto& code = write.on;
		for (size_t i = 0; i + 5 <= code.size(); i++) {
			// call rel32, jmp rel32, or the second byte of a two-byte jcc rel32.
			const bool jump = code[i] == 0xe8 || code[i] == 0xe9 ||
			                  (i != 0 && code[i - 1] == 0x0f && (code[i] & 0xf0u) == 0x80);
			if (!jump) {
				continue;
			}
			uint32_t distance = 0;
			for (size_t byte = 0; byte < 4; byte++) {
				distance |= static_cast<uint32_t>(code[i + 1 + byte]) << (byte * 8);
			}
			const auto target = write.source_address + i + 5 +
			                    static_cast<uint64_t>(
			                        static_cast<int64_t>(static_cast<int32_t>(distance)));
			if (target >= cave.source_address && target - cave.source_address < cave.on.size()) {
				return true;
			}
		}
	}
	return false;
}

} // namespace Loader::GamePatch

#endif // KYTY_LOADER_CHEAT_WRITES_H_
