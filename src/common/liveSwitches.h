#ifndef KYTY_COMMON_LIVE_SWITCHES_H_
#define KYTY_COMMON_LIVE_SWITCHES_H_

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

// Diagnostic switches that follow kyty_switches.txt while the emulator runs: saving the file
// applies the switches listed in liveSwitches.cpp within about a second. Other switches are read
// once and change at the next start. A switch that is not in the file comes from the environment.
namespace LiveSwitches {

using Entries = std::vector<std::pair<std::string, std::string>>;

// Reads NAME=VALUE lines (# comments). Returns false when the file cannot be opened.
bool ReadFile(const std::string& path, Entries& entries);
// Takes the file's start-up entries and watches it for changes from then on.
void Watch(const std::string& path, Entries entries);

// The switch's current text, empty when unset.
[[nodiscard]] std::string Get(const char* name);
// Changes whenever the file's switches do.
[[nodiscard]] uint32_t Generation() noexcept;

// Set and not "0".
[[nodiscard]] bool Enabled(const char* name);
// -1 unset, 0 off, 1 on.
[[nodiscard]] int Tristate(const char* name);
[[nodiscard]] uint64_t Number(const char* name, uint64_t fallback);
// <hex hash>[,<hex hash>...]
[[nodiscard]] std::vector<uint64_t> Hashes(const char* name);

// A parsed switch, parsed again only after a change. Not shared between threads: declare it
// static thread_local at its use.
template <typename T>
class Cached {
public:
	explicit Cached(std::function<T()> parse): m_parse(std::move(parse)) {}
	const T& Value() {
		const auto generation = Generation();
		if (generation != m_generation) {
			m_generation = generation;
			m_value      = m_parse();
		}
		return m_value;
	}

private:
	std::function<T()> m_parse;
	T                  m_value {};
	uint32_t           m_generation = UINT32_MAX;
};

class Flag: public Cached<bool> {
public:
	explicit Flag(const char* name): Cached<bool>([name] { return Enabled(name); }) {}
};

class HashList: public Cached<std::vector<uint64_t>> {
public:
	explicit HashList(const char* name)
	    : Cached<std::vector<uint64_t>>([name] { return Hashes(name); }) {}
	[[nodiscard]] bool Empty() { return Value().empty(); }
	[[nodiscard]] bool Contains(uint64_t hash) {
		for (const auto value: Value()) {
			if (value == hash) return true;
		}
		return false;
	}
};

} // namespace LiveSwitches

#endif
