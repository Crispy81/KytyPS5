#ifndef SRC_COMMON_TITLEGROUPS_H_
#define SRC_COMMON_TITLEGROUPS_H_

#include <string_view>

// Games that share an engine share its fixes. One line per game; a fix that suits only one of
// them stays with its title ID.
namespace TitleGroups {

// Capcom's RE Engine.
inline constexpr std::string_view RE_ENGINE[] = {
    "PPSA31246", // Resident Evil Requiem
    "PPSA02530", // Pragmata
};

inline constexpr bool IsReEngine(std::string_view title_id) {
	for (const auto title: RE_ENGINE) {
		if (title == title_id) {
			return true;
		}
	}
	return false;
}

} // namespace TitleGroups

#endif // SRC_COMMON_TITLEGROUPS_H_
