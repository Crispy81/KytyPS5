#include "graphics/presentation/cheatsOverlay.h"

#include "common/logging/log.h"

#include "imgui.h"
#include "loader/gamePatch.h"

#include <SDL3/SDL_keycode.h>

#include <algorithm>
#include <atomic>
#include <cstdio>

namespace Libs::Graphics {

namespace {

constexpr size_t PageSize = 10;

std::atomic<bool>     g_visible {false};
std::atomic<size_t>   g_page {0};
std::atomic<uint64_t> g_revision {0};

} // namespace

bool CheatsPanelVisible() noexcept {
	return g_visible.load(std::memory_order_acquire);
}

void ToggleCheatsPanel() noexcept {
	const bool visible = !g_visible.load(std::memory_order_acquire);
	g_visible.store(visible, std::memory_order_release);
	g_revision.fetch_add(1, std::memory_order_acq_rel);
	LOGF("Cheats panel: %s (F3), %zu cheats loaded\n", visible ? "shown" : "hidden",
	     Loader::GamePatch::ListCheats().size());
}

bool CheatsPanelKey(int32_t sdl_keycode) noexcept {
	if (!CheatsPanelVisible()) {
		return false;
	}
	const auto key   = static_cast<SDL_Keycode>(sdl_keycode);
	const auto count = Loader::GamePatch::ListCheats().size();
	const auto pages = std::max<size_t>(1, (count + PageSize - 1) / PageSize);
	if (key == SDLK_PAGEDOWN || key == SDLK_PAGEUP) {
		const auto page = g_page.load(std::memory_order_acquire);
		g_page.store(key == SDLK_PAGEDOWN ? (page + 1) % pages : (page + pages - 1) % pages,
		             std::memory_order_release);
		g_revision.fetch_add(1, std::memory_order_acq_rel);
		return true;
	}
	if (key < SDLK_0 || key > SDLK_9) {
		return false;
	}
	// 1-9 are the page's first nine cheats, 0 its tenth.
	const size_t slot  = key == SDLK_0 ? 9 : static_cast<size_t>(key - SDLK_1);
	const size_t index = std::min(g_page.load(std::memory_order_acquire), pages - 1) * PageSize + slot;
	const auto   list  = Loader::GamePatch::ListCheats();
	if (index < list.size() && list[index].usable) {
		(void)Loader::GamePatch::SetCheatEnabled(index, !list[index].enabled);
		g_revision.fetch_add(1, std::memory_order_acq_rel);
	}
	return true;
}

uint64_t CheatsPanelRevision() noexcept {
	return g_revision.load(std::memory_order_acquire) + Loader::GamePatch::CheatsRevision();
}

void DrawCheatsPanel(vk::Extent2D extent) {
	if (!CheatsPanelVisible()) {
		return;
	}
	static uint64_t drawn_revision = 0;
	if (const auto revision = g_revision.load(std::memory_order_acquire); revision != drawn_revision) {
		drawn_revision = revision;
		LOGF("Cheats panel: drawing at %ux%u\n", extent.width, extent.height);
	}
	const auto list  = Loader::GamePatch::ListCheats();
	const auto pages = std::max<size_t>(1, (list.size() + PageSize - 1) / PageSize);
	const auto page  = std::min(g_page.load(std::memory_order_acquire), pages - 1);
	const float scale =
	    std::clamp(static_cast<float>(extent.height) / 1080.0f, 0.75f, 1.5f);
	ImGui::SetNextWindowPos({12.0f * scale, 12.0f * scale}, ImGuiCond_Always);
	ImGui::SetNextWindowBgAlpha(0.85f);
	constexpr ImGuiWindowFlags FLAGS =
	    ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoNav |
	    ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
	    ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_AlwaysAutoResize;
	ImGui::PushFont(nullptr, 15.0f * scale);
	ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 8.0f * scale);
	ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {12.0f * scale, 10.0f * scale});
	if (ImGui::Begin("##kyty_cheats_panel", nullptr, FLAGS)) {
		ImGui::TextUnformatted("Cheats");
		if (list.empty()) {
			ImGui::TextDisabled("No cheats loaded for this game.");
			ImGui::TextDisabled("Add them in the launcher's Cheats and patches dialog.");
		}
		for (size_t slot = 0; slot < PageSize; slot++) {
			const auto index = page * PageSize + slot;
			if (index >= list.size()) {
				break;
			}
			const auto& cheat = list[index];
			const char  key   = slot == 9 ? '0' : static_cast<char>('1' + slot);
			const auto  color = !cheat.usable  ? ImVec4(0.55f, 0.55f, 0.55f, 1.0f)
			                    : cheat.enabled ? ImVec4(0.38f, 0.86f, 0.47f, 1.0f)
			                                    : ImVec4(0.85f, 0.85f, 0.85f, 1.0f);
			ImGui::TextColored(color, "[%c] %-3s %s", key,
			                   !cheat.usable ? "n/a" : cheat.enabled ? "ON" : "off",
			                   cheat.name.c_str());
		}
		ImGui::Separator();
		if (pages > 1) {
			ImGui::TextDisabled("Page %zu of %zu   PgUp/PgDn page", page + 1, pages);
		}
		ImGui::TextDisabled("1-9, 0 switch   F3 hide");
	}
	ImGui::End();
	ImGui::PopStyleVar(2);
	ImGui::PopFont();
}

} // namespace Libs::Graphics
