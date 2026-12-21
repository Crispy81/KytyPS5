#ifndef KYTY_COMMON_PKGARCHIVE_H_
#define KYTY_COMMON_PKGARCHIVE_H_

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace Common {

// Read-only, on-demand reader for a PS5 debug/fake package (.pkg / .fpkg).
// The outer PFS is read directly from the package and the inner data-first PFS image
// (NAPS + Kraken) is decoded span by span, so the game never has to be extracted.
class PkgArchive {
public:
	struct Entry {
		uint64_t id      = 0;
		uint64_t size    = 0;
		bool     is_file = false;
	};
	struct DirEntry {
		std::string name;
		bool        is_file = false;
	};
	struct Impl;

	static std::unique_ptr<PkgArchive> Open(const std::filesystem::path& path);

	~PkgArchive();

	[[nodiscard]] std::optional<Entry> Find(std::string_view member) const;
	[[nodiscard]] std::vector<DirEntry> List(std::string_view member) const;
	// Thread-safe: decoded spans are serialized and cached internally.
	[[nodiscard]] uint64_t Read(uint64_t id, uint64_t offset, uint32_t size, void* data);

private:
	explicit PkgArchive(std::unique_ptr<Impl> impl);
	std::unique_ptr<Impl> m_impl;
};

} // namespace Common

#endif /* KYTY_COMMON_PKGARCHIVE_H_ */
