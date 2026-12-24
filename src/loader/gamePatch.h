#ifndef KYTY_LOADER_GAME_PATCH_H_
#define KYTY_LOADER_GAME_PATCH_H_

#include "common/common.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace Loader {

struct Program;

namespace GamePatch {

bool Apply(const std::filesystem::path& plan_path, Program* main_program,
           const std::vector<Program*>& programs);
bool ApplyPending(Program* program);
void Clear();

// Live cheats: every cheat in the file stays loaded once the game module matches, so each can
// be switched while the game runs. Edits to the cheat file apply within half a second.
struct CheatInfo {
	std::string name;
	bool        enabled = false;
	bool        usable  = true; // False when its bytes do not match the running game.
};
[[nodiscard]] std::vector<CheatInfo> ListCheats();
// Switches a cheat in the running game and records the state in the cheat file.
bool SetCheatEnabled(size_t index, bool enabled);
// Changes whenever the cheat list or a cheat's state changes.
[[nodiscard]] uint64_t CheatsRevision();

} // namespace GamePatch

} // namespace Loader

#endif // KYTY_LOADER_GAME_PATCH_H_
