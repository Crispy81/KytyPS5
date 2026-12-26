#include "loader/gamePatch.h"

#include "common/assert.h"
#include "common/stringUtils.h"
#include "common/virtualMemory.h"
#include "kernel/memory.h"
#include "loader/cheatWrites.h"
#include "loader/elf.h"
#include "loader/runtimeLinker.h"
#include "loader/systemContent.h"

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h> // IWYU pragma: keep
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace Loader::GamePatch {

namespace {

constexpr uint64_t kPageSize = 0x4000;

struct Plan {
	std::string           title_id;
	std::string           version;
	std::string           process;
	std::vector<Mod>      mods;
	std::vector<uint64_t> cave_pages;
};

using Json = nlohmann::json;

// Guards everything below; the game, the cheat-file watcher and the overlay all reach it.
std::mutex                      g_mutex;
std::unique_ptr<Plan>           g_pending_plan;
std::unique_ptr<Plan>           g_active_plan; // Matched and applied.
const Program*                  g_program     = nullptr;
uint64_t                        g_source_base = 0;
std::filesystem::path           g_plan_path;
std::filesystem::file_time_type g_plan_time {};
std::atomic<uint64_t>           g_revision {0};
std::atomic<bool>               g_watching {false};

bool Fail(std::string* error, std::string message) {
	*error = std::move(message);
	return false;
}

bool ParseBytes(const std::string& text, std::vector<uint8_t>* bytes) {
	if (text.empty() || (text.size() % 2) != 0) {
		return false;
	}

	bytes->resize(text.size() / 2);
	for (size_t index = 0; index < bytes->size(); index++) {
		(*bytes)[index] = static_cast<uint8_t>(std::stoul(text.substr(index * 2, 2), nullptr, 16));
	}
	return true;
}

// Every cheat in the file, enabled or not, so any of them can be switched on in game.
bool LoadPlan(const std::filesystem::path& path, Plan* plan, std::string* error) {
	std::ifstream file(path, std::ios::binary);
	if (!file) {
		return Fail(error, "could not read cheat file");
	}

	const auto root = Json::parse(file, nullptr, false);
	if (!root.is_object() || !root.contains("id") || !root.contains("version") ||
	    !root.contains("process") || !root.contains("mods")) {
		return Fail(error, "expected a GoldHEN-style mods JSON file");
	}
	try {
		plan->title_id = root["id"].get<std::string>();
		plan->version  = root["version"].get<std::string>();
		plan->process  = root["process"].get<std::string>();

		for (const auto& entry: root["mods"]) {
			Mod mod;
			mod.name    = entry["name"].get<std::string>();
			mod.enabled = entry.value("enabled", true);
			mod.process = entry.value("process", plan->process);
			for (const auto& memory: entry["memory"]) {
				Write write;
				write.source_address =
				    std::stoull(memory["offset"].get<std::string>(), nullptr, 16);
				if (!ParseBytes(memory["off"].get<std::string>(), &write.off) ||
				    !ParseBytes(memory["on"].get<std::string>(), &write.on) ||
				    write.off.size() != write.on.size()) {
					return Fail(error, "invalid mod memory bytes in " + mod.name);
				}
				mod.writes.push_back(std::move(write));
			}
			plan->mods.push_back(std::move(mod));
		}
	} catch (const std::exception& e) {
		return Fail(error, std::string("invalid cheat file: ") + e.what());
	}
	FindBases(&plan->mods);
	return true;
}

bool IsForProcess(const Mod& mod, const std::string& process) {
	return Common::EqualNoCase(mod.process, process);
}

// One package can hold several games (Uncharted 4 and Lost Legacy), each its own executable: a
// cheat names its executable with "process", and only those for the loaded one are kept.
// False when the file has nothing for it.
bool KeepProcess(Plan* plan, const std::string& process) {
	const bool file_matches = Common::EqualNoCase(plan->process, process);
	std::erase_if(plan->mods, [&](const Mod& mod) { return !IsForProcess(mod, process); });
	if (!file_matches && plan->mods.empty()) {
		return false;
	}
	plan->process = process;
	return true;
}

bool ValidateGame(const Plan& plan, const Program* main_program, std::string* error) {
	if (main_program == nullptr || main_program->base_vaddr == 0) {
		return Fail(error, "main executable is not loaded");
	}
	std::string title_id;
	std::string version;
	if (!SystemContentParamSfoGetString("TITLE_ID", &title_id) ||
	    !SystemContentParamSfoGetString("APP_VER", &version) ||
	    !Common::EqualNoCase(main_program->file_name.filename().string(), plan.process) ||
	    !Common::EqualNoCase(title_id, plan.title_id) || version != plan.version) {
		return Fail(error, "cheat file does not match the loaded game");
	}
	return true;
}

uint64_t Translate(const Program& program, uint64_t source_base, uint64_t source_address) {
	if (source_address >= source_base) {
		return program.base_vaddr + source_address - source_base;
	}
	return program.base_vaddr - (source_base - source_address);
}

bool IsInsideProgram(const Program& program, uint64_t address, size_t size) {
	return size != 0 && address >= program.base_vaddr &&
	       address + size <= program.base_vaddr + program.mapped_size;
}

bool Equals(uint64_t address, const std::vector<uint8_t>& bytes) {
	return std::memcmp(reinterpret_cast<const void*>(address), bytes.data(), bytes.size()) == 0;
}

// Places a cheat's writes; false when one of its in-module writes does not find its off bytes.
bool TranslateMod(Mod* mod, const Program& program, uint64_t source_base) {
	for (auto& write: mod->writes) {
		write.target_address = Translate(program, source_base, write.source_address);
		if (write.in_base) {
			continue; // Matched against its base cheat when the file was read.
		}
		const bool inside = IsInsideProgram(program, write.target_address, write.off.size());
		if (!inside && IsCaveWrite(write)) {
			continue;
		}
		if (!IsZero(write.off) && (!inside || !Equals(write.target_address, write.off))) {
			return false;
		}
	}
	return true;
}

// Enabled cheats must all match the module; a disabled one that does not is kept unusable.
bool TranslateAndValidate(Plan* plan, const Program& program, uint64_t source_base) {
	for (auto& mod: plan->mods) {
		mod.usable = TranslateMod(&mod, program, source_base);
		if (mod.enabled && !mod.usable) {
			return false;
		}
	}
	return true;
}

bool Matches(Plan* plan, const Program& program, uint64_t* source_base) {
	// The anchor comes from an enabled cheat when there is one, as only those must match.
	const Write* anchor = nullptr;
	for (int pass = 0; pass < 2 && anchor == nullptr; pass++) {
		for (const auto& mod: plan->mods) {
			if (pass == 0 && !mod.enabled) {
				continue;
			}
			for (const auto& write: mod.writes) {
				if (anchor == nullptr && !write.in_base && !IsCaveWrite(write)) {
					anchor = &write;
				}
			}
		}
	}
	if (anchor == nullptr || program.mapped_size < anchor->off.size()) {
		return false;
	}

	// The anchor's bytes can occur many times in the module (a common instruction), so every
	// placement is tried, plus offsets taken as relative to the module base, and the one where
	// the most cheats find their bytes wins. Enabled cheats must all match. A cheat that edits
	// another's code says nothing about the module, so it does not count.
	const auto total = static_cast<size_t>(std::count_if(
	    plan->mods.begin(), plan->mods.end(), [](const Mod& mod) { return mod.base.empty(); }));
	bool     found_any  = false;
	uint64_t best_base  = 0;
	size_t   best_score = 0;
	const auto consider = [&](uint64_t base) {
		size_t score = 0;
		for (auto& mod: plan->mods) {
			if (TranslateMod(&mod, program, base)) {
				score += mod.base.empty() ? 1 : 0;
			} else if (mod.enabled) {
				return;
			}
		}
		if (!found_any || score > best_score) {
			found_any  = true;
			best_base  = base;
			best_score = score;
		}
	};
	consider(0);
	const auto* ehdr = program.elf->GetEhdr();
	const auto* phdr = program.elf->GetPhdr();
	for (Elf64_Half index = 0; index < ehdr->e_phnum && best_score < total; index++) {
		const auto& segment = phdr[index];
		if ((segment.p_type != PT_LOAD && segment.p_type != PT_OS_RELRO) ||
		    segment.p_filesz < anchor->off.size()) {
			continue;
		}

		const auto* begin = reinterpret_cast<const uint8_t*>(program.base_vaddr + segment.p_vaddr);
		const auto* end   = begin + segment.p_filesz;
		for (const auto* current = begin; current < end && best_score < total;) {
			const auto* found = std::search(current, end, anchor->off.begin(), anchor->off.end());
			if (found == end) {
				break;
			}
			const auto rva = static_cast<uint64_t>(found - begin) + segment.p_vaddr;
			if (anchor->source_address >= rva) {
				consider(anchor->source_address - rva);
			}
			current = found + 1;
		}
	}
	if (!found_any || best_score == 0) {
		return false;
	}
	*source_base = best_base;
	return TranslateAndValidate(plan, program, best_base);
}

void ReleaseCaves(std::vector<uint64_t>* cave_pages) {
	for (auto page = cave_pages->rbegin(); page != cave_pages->rend(); ++page) {
		EXIT_IF(!Libs::LibKernel::Memory::FreeGuestMemory(*page, kPageSize));
	}
	cave_pages->clear();
}

// Allocates the cave pages a cheat writes outside the module, keeping pages already held.
bool AllocateCaves(const Mod& mod, const Program& program, std::vector<uint64_t>* cave_pages,
                   std::string* error) {
	for (const auto& write: mod.writes) {
		if (write.in_base || IsInsideProgram(program, write.target_address, write.off.size())) {
			continue;
		}
		if (!IsCaveWrite(write)) {
			return Fail(error, "non-zero write is outside the matched module");
		}
		const auto write_end = write.target_address + write.off.size();
		for (auto page = write.target_address & ~(kPageSize - 1); page < write_end;
		     page += kPageSize) {
			if (std::find(cave_pages->begin(), cave_pages->end(), page) != cave_pages->end()) {
				continue;
			}
			const auto allocated = Libs::LibKernel::Memory::AllocateRuntimeMemory(
			    page, kPageSize, Common::VirtualMemory::Mode::ExecuteReadWrite,
			    "game_cheat_code_cave", true);
			if (allocated != page) {
				if (allocated != 0) {
					Libs::LibKernel::Memory::FreeGuestMemory(allocated, kPageSize);
				}
				return Fail(error, "could not allocate code-cave page");
			}
			cave_pages->push_back(page);
		}
	}
	return true;
}

// Writes into the running game: code pages are read-only, so each write opens its pages for
// the copy and restores their protection after it.
bool WriteGuest(uint64_t address, const std::vector<uint8_t>& bytes) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	DWORD old = 0;
	if (VirtualProtect(reinterpret_cast<void*>(address), bytes.size(), PAGE_EXECUTE_READWRITE,
	                   &old) == 0) {
		return false;
	}
	std::memcpy(reinterpret_cast<void*>(address), bytes.data(), bytes.size());
	DWORD ignored = 0;
	VirtualProtect(reinterpret_cast<void*>(address), bytes.size(), old, &ignored);
#else
	if (!Common::VirtualMemory::Protect(address & ~(kPageSize - 1),
	                                    ((address + bytes.size() + kPageSize - 1) & ~(kPageSize - 1)) -
	                                        (address & ~(kPageSize - 1)),
	                                    Common::VirtualMemory::Mode::ExecuteReadWrite)) {
		return false;
	}
	std::memcpy(reinterpret_cast<void*>(address), bytes.data(), bytes.size());
#endif
	return Common::VirtualMemory::FlushInstructionCache(address, bytes.size());
}

bool WriteCaves(const Mod& mod, const Program& program) {
	for (const auto& write: mod.writes) {
		if (!write.in_base && !IsInsideProgram(program, write.target_address, write.on.size()) &&
		    !WriteGuest(write.target_address, write.on)) {
			return false;
		}
	}
	return true;
}

// Switches a cheat's in-module bytes; its caves outside the module are already written. Code it
// jumps to goes in before the jump, and stays when the cheat goes off: the game may be in it.
bool SwitchMod(const Mod& mod, const Program& program, bool on) {
	for (const bool added_code: {true, false}) {
		for (const auto& write: mod.writes) {
			if (IsJumpTarget(mod, write) != added_code || (added_code && !on)) {
				continue;
			}
			if ((write.in_base ||
			     IsInsideProgram(program, write.target_address, write.on.size())) &&
			    !WriteGuest(write.target_address, on ? write.on : write.off)) {
				return false;
			}
		}
	}
	return true;
}

Mod* FindMod(std::vector<Mod>* mods, const std::string& name) {
	const auto mod = std::find_if(mods->begin(), mods->end(),
	                              [&](const Mod& entry) { return entry.name == name; });
	return mod == mods->end() ? nullptr : &*mod;
}

// A cheat that edits another's code is only usable while that one is.
void DropWithoutBase(std::vector<Mod>* mods) {
	for (auto& mod: *mods) {
		if (!mod.base.empty()) {
			const auto* base = FindMod(mods, mod.base);
			mod.usable       = mod.usable && base != nullptr && base->usable;
		}
	}
}

// Placing a cheat's code also resets the edits other cheats made to it: this puts them back.
bool ReapplyEdits(std::vector<Mod>* mods, const Program& program) {
	bool ok = true;
	for (const auto& mod: *mods) {
		if (mod.usable && mod.enabled && !mod.base.empty()) {
			ok = SwitchMod(mod, program, true) && ok;
		}
	}
	return ok;
}

bool ApplyPlan(Plan* plan, const Program& program, std::string* error) {
	for (auto& mod: plan->mods) {
		if (!mod.usable) {
			continue;
		}
		if (!AllocateCaves(mod, program, &plan->cave_pages, error)) {
			if (mod.enabled) {
				ReleaseCaves(&plan->cave_pages);
				return false;
			}
			mod.usable = false;
		}
	}
	DropWithoutBase(&plan->mods);
	for (const auto& mod: plan->mods) {
		if (mod.usable && !WriteCaves(mod, program)) {
			return Fail(error, "could not write a code cave for " + mod.name);
		}
	}
	for (const auto& mod: plan->mods) {
		if (mod.usable && mod.enabled && !SwitchMod(mod, program, true)) {
			return Fail(error, "could not apply " + mod.name);
		}
	}
	if (!ReapplyEdits(&plan->mods, program)) {
		return Fail(error, "could not apply a cheat that edits another");
	}
	return true;
}

// Reconciles the running game with the cheat file: switches cheats whose state changed, adds
// new ones and turns off removed ones.
void ReloadUnlocked() {
	Plan        plan;
	std::string error;
	if (!LoadPlan(g_plan_path, &plan, &error)) {
		::printf("Game cheat reload error: %s\n", error.c_str());
		return;
	}
	(void)KeepProcess(&plan, g_program->file_name.filename().string());
	auto&       active  = *g_active_plan;
	const auto& program = *g_program;
	std::vector<Mod> mods;
	for (auto& mod: plan.mods) {
		auto existing = std::find_if(active.mods.begin(), active.mods.end(),
		                             [&](const Mod& old) { return old.name == mod.name; });
		if (existing != active.mods.end() && existing->writes == mod.writes &&
		    existing->base == mod.base) {
			if (existing->usable && existing->enabled != mod.enabled) {
				if (SwitchMod(*existing, program, mod.enabled)) {
					existing->enabled = mod.enabled;
					::printf("Game cheat %s: %s\n", mod.enabled ? "on" : "off", mod.name.c_str());
				}
			}
			mods.push_back(std::move(*existing));
			active.mods.erase(existing);
			continue;
		}
		if (existing != active.mods.end()) {
			// Same name, new bytes: the old version goes off before the new one is placed.
			if (existing->usable && existing->enabled) {
				(void)SwitchMod(*existing, program, false);
			}
			active.mods.erase(existing);
		}
		mod.usable = TranslateMod(&mod, program, g_source_base) &&
		             AllocateCaves(mod, program, &active.cave_pages, &error) &&
		             WriteCaves(mod, program);
		if (!mod.usable) {
			::printf("Game cheat %s does not match the running game\n", mod.name.c_str());
		} else if (mod.enabled && SwitchMod(mod, program, true)) {
			::printf("Game cheat injected: %s\n", mod.name.c_str());
		}
		mods.push_back(std::move(mod));
	}
	for (const auto& removed: active.mods) {
		if (removed.usable && removed.enabled) {
			(void)SwitchMod(removed, program, false);
		}
		::printf("Game cheat removed: %s\n", removed.name.c_str());
	}
	DropWithoutBase(&mods);
	(void)ReapplyEdits(&mods, program);
	active.mods = std::move(mods);
	g_revision.fetch_add(1, std::memory_order_acq_rel);
}

std::filesystem::file_time_type PlanTime() {
	std::error_code error;
	const auto      time = std::filesystem::last_write_time(g_plan_path, error);
	return error ? std::filesystem::file_time_type {} : time;
}

// Applies cheat-file edits (from the launcher, or a text editor) while the game runs.
void StartWatcher() {
	if (g_watching.exchange(true)) {
		return;
	}
	std::thread([] {
		for (;;) {
			std::this_thread::sleep_for(std::chrono::milliseconds(500));
			std::scoped_lock lock(g_mutex);
			if (g_active_plan == nullptr) {
				continue;
			}
			const auto time = PlanTime();
			if (time == std::filesystem::file_time_type {} || time == g_plan_time) {
				continue;
			}
			g_plan_time = time;
			ReloadUnlocked();
		}
	}).detach();
}

// Records the in-game switches in the cheat file, so the launcher and the next launch see them.
void SaveStatesUnlocked() {
	std::ifstream input(g_plan_path, std::ios::binary);
	auto          root = Json::parse(input, nullptr, false);
	input.close();
	if (!root.is_object() || !root.contains("mods") || !root["mods"].is_array()) {
		return;
	}
	for (auto& entry: root["mods"]) {
		const auto name = entry.value("name", std::string {});
		const auto mod  = std::find_if(g_active_plan->mods.begin(), g_active_plan->mods.end(),
		                               [&](const Mod& m) { return m.name == name; });
		if (mod != g_active_plan->mods.end()) {
			entry["enabled"] = mod->enabled;
		}
	}
	std::ofstream output(g_plan_path, std::ios::binary | std::ios::trunc);
	output << root.dump(4);
	output.close();
	g_plan_time = PlanTime();
}

} // namespace

bool Apply(const std::filesystem::path& plan_path, Program* main_program,
           const std::vector<Program*>& programs) {
	Plan        plan;
	std::string error;
	if (!LoadPlan(plan_path, &plan, &error)) {
		::printf("Game cheat error: %s\n", error.c_str());
		return false;
	}
	// A cheat file written for another executable of the package is left out instead of
	// stopping the game.
	if (main_program != nullptr &&
	    !KeepProcess(&plan, main_program->file_name.filename().string())) {
		::printf("Game cheat: skipped, the cheat file is for %s, not %s\n", plan.process.c_str(),
		         main_program->file_name.filename().string().c_str());
		return true;
	}
	if (!ValidateGame(plan, main_program, &error)) {
		::printf("Game cheat error: %s\n", error.c_str());
		return false;
	}
	if (plan.mods.empty()) {
		return true;
	}

	{
		std::scoped_lock lock(g_mutex);
		g_plan_path    = plan_path;
		g_plan_time    = PlanTime();
		g_pending_plan = std::make_unique<Plan>(std::move(plan));
	}
	for (auto* program: programs) {
		if (!ApplyPending(program)) {
			return false;
		}
		std::scoped_lock lock(g_mutex);
		if (g_pending_plan == nullptr) {
			return true;
		}
	}
	::printf("Game cheat: waiting for the matching module\n");
	return true;
}

bool ApplyPending(Program* program) {
	std::scoped_lock lock(g_mutex);
	uint64_t         source_base = 0;
	if (g_pending_plan == nullptr || program == nullptr || program->elf == nullptr ||
	    !Matches(g_pending_plan.get(), *program, &source_base)) {
		return true;
	}
	::printf("Game cheat: matched %s with source base 0x%llx\n",
	         program->file_name.filename().string().c_str(),
	         static_cast<unsigned long long>(source_base));

	std::string error;
	if (!ApplyPlan(g_pending_plan.get(), *program, &error)) {
		ReleaseCaves(&g_pending_plan->cave_pages);
		g_pending_plan.reset();
		::printf("Game cheat error: %s\n", error.c_str());
		return false;
	}

	for (const auto& mod: g_pending_plan->mods) {
		if (mod.enabled) {
			::printf("Successfully applied cheat: %s\n", mod.name.c_str());
		}
	}
	g_active_plan = std::move(g_pending_plan);
	g_program     = program;
	g_source_base = source_base;
	g_revision.fetch_add(1, std::memory_order_acq_rel);
	StartWatcher();
	return true;
}

void Clear() {
	std::scoped_lock lock(g_mutex);
	if (g_pending_plan != nullptr) {
		ReleaseCaves(&g_pending_plan->cave_pages);
	}
	g_pending_plan.reset();
	if (g_active_plan != nullptr) {
		ReleaseCaves(&g_active_plan->cave_pages);
	}
	g_active_plan.reset();
	g_program = nullptr;
	g_revision.fetch_add(1, std::memory_order_acq_rel);
}

std::vector<CheatInfo> ListCheats() {
	std::scoped_lock       lock(g_mutex);
	std::vector<CheatInfo> list;
	if (g_active_plan != nullptr) {
		for (const auto& mod: g_active_plan->mods) {
			list.push_back({mod.name, mod.enabled, mod.usable});
		}
	}
	return list;
}

bool SetCheatEnabled(size_t index, bool enabled) {
	std::scoped_lock lock(g_mutex);
	if (g_active_plan == nullptr || index >= g_active_plan->mods.size()) {
		return false;
	}
	auto& mods = g_active_plan->mods;
	auto& mod  = mods[index];
	if (!mod.usable || mod.enabled == enabled) {
		return mod.usable;
	}
	const auto set = [&](Mod* entry) {
		if (!SwitchMod(*entry, *g_program, enabled)) {
			return false;
		}
		entry->enabled = enabled;
		::printf("Game cheat %s: %s\n", enabled ? "on" : "off", entry->name.c_str());
		return true;
	};
	// A cheat that edits another's code needs that one on, and goes off with it.
	if (enabled) {
		auto* base = mod.base.empty() ? nullptr : FindMod(&mods, mod.base);
		if (base != nullptr && !base->enabled && !set(base)) {
			return false;
		}
	} else {
		for (auto& other: mods) {
			if (other.base == mod.name && other.usable && other.enabled && !set(&other)) {
				return false;
			}
		}
	}
	if (!set(&mod)) {
		return false;
	}
	(void)ReapplyEdits(&mods, *g_program);
	SaveStatesUnlocked();
	g_revision.fetch_add(1, std::memory_order_acq_rel);
	return true;
}

uint64_t CheatsRevision() {
	return g_revision.load(std::memory_order_acquire);
}

} // namespace Loader::GamePatch
