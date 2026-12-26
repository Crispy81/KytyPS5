#include "graphics/presentation/cheatsOverlay.h"

#include "common/logging/log.h"
#include "graphics/presentation/overlayCheck.h"

#include "imgui.h"
#include "loader/gamePatch.h"
#include "loader/systemContent.h"

#include <SDL3/SDL_gamepad.h>
#include <SDL3/SDL_keycode.h>
#include <SDL3/SDL_timer.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <initializer_list>
#include <mutex>
#include <string>

namespace Libs::Graphics {

namespace {

constexpr size_t   PageSize     = 10;
constexpr uint64_t ComboHoldMs  = 500;
constexpr float    SwitchAnimMs = 140.0f;

std::atomic<bool>     g_visible {false};
std::atomic<size_t>   g_page {0};
std::atomic<size_t>   g_selected {0};
std::atomic<uint64_t> g_revision {0};

ImFont* g_font_regular = nullptr;
ImFont* g_font_bold    = nullptr;

// L3 + R3 held together for ComboHoldMs toggles the panel.
std::mutex g_pad_mutex;
bool       g_l3          = false;
bool       g_r3          = false;
uint64_t   g_combo_since = 0;
bool       g_combo_fired = false;
// Controller buttons whose press the panel took, so their release stays out of the game too.
std::array<bool, SDL_GAMEPAD_BUTTON_COUNT> g_pad_consumed {};

// Switch knob positions (0 off, 1 on), eased toward each cheat's state.
std::array<float, 256> g_knob {};
uint64_t               g_last_draw_ms = 0;

ImU32 Rgba(int r, int g, int b, int a = 255) {
	return IM_COL32(r, g, b, a);
}

void Touch() {
	g_revision.fetch_add(1, std::memory_order_acq_rel);
}

void SetVisible(bool visible, const char* source) {
	g_visible.store(visible, std::memory_order_release);
	g_last_draw_ms = 0;
	Touch();
	if (visible) {
		RequestOverlayCheck("F3", {150, 1500});
	} else {
		RequestOverlayCheck("F3", {});
	}
	LOGF("Cheats panel: %s (%s), %zu cheats loaded\n", visible ? "shown" : "hidden", source,
	     Loader::GamePatch::ListCheats().size());
}

void Select(size_t index, size_t count) {
	if (count == 0) {
		return;
	}
	index = std::min(index, count - 1);
	g_selected.store(index, std::memory_order_release);
	g_page.store(index / PageSize, std::memory_order_release);
	Touch();
}

void ToggleCheat(size_t index) {
	const auto list = Loader::GamePatch::ListCheats();
	if (index < list.size() && list[index].usable) {
		(void)Loader::GamePatch::SetCheatEnabled(index, !list[index].enabled);
		Touch();
	}
}

void Move(int delta) {
	const auto count = Loader::GamePatch::ListCheats().size();
	if (count == 0) {
		return;
	}
	const auto current = static_cast<int64_t>(g_selected.load(std::memory_order_acquire));
	const auto total   = static_cast<int64_t>(count);
	Select(static_cast<size_t>(((current + delta) % total + total) % total), count);
}

void TurnPage(bool forward) {
	const auto count = Loader::GamePatch::ListCheats().size();
	const auto pages = std::max<size_t>(1, (count + PageSize - 1) / PageSize);
	const auto page  = g_page.load(std::memory_order_acquire);
	Select((forward ? (page + 1) % pages : (page + pages - 1) % pages) * PageSize, count);
}

std::string GameLine() {
	std::string title;
	std::string title_id;
	std::string version;
	(void)Loader::SystemContentParamSfoGetString("TITLE", &title);
	(void)Loader::SystemContentParamSfoGetString("TITLE_ID", &title_id);
	(void)Loader::SystemContentParamSfoGetString("APP_VER", &version);
	std::string line = title.empty() ? title_id : title;
	if (!title_id.empty() && !title.empty()) {
		line += "  |  " + title_id;
	}
	if (!version.empty()) {
		line += "  |  v" + version;
	}
	return line;
}

// Colors and text sizes of the card, a console's quick menu.
constexpr ImU32 CARD      = IM_COL32(26, 29, 38, 242);
constexpr ImU32 TEXT_MAIN = IM_COL32(236, 239, 247, 255);
constexpr ImU32 TEXT_DIM  = IM_COL32(150, 157, 178, 255);
constexpr ImU32 ACCENT    = IM_COL32(110, 172, 255, 255);

constexpr float TITLE_SIZE = 26.0f;
constexpr float TEXT_SIZE  = 19.0f;
constexpr float SMALL_SIZE = 15.0f;

float CardScale(vk::Extent2D extent) {
	return std::clamp(static_cast<float>(extent.height) / 1080.0f, 0.75f, 1.6f);
}

// A pill switch whose knob sits at `knob` (0 off, 1 on).
void DrawSwitch(ImDrawList* draw, ImVec2 pos, float height, float knob) {
	const float width  = height * 1.8f;
	const float radius = height * 0.5f;
	const auto  mix    = [knob](int off, int on) {
		return static_cast<int>(static_cast<float>(off) + static_cast<float>(on - off) * knob);
	};
	draw->AddRectFilled(pos, {pos.x + width, pos.y + height},
	                    Rgba(mix(72, 64), mix(77, 146), mix(94, 255)), radius);
	draw->AddCircleFilled({pos.x + radius + (width - height) * knob, pos.y + radius},
	                      radius * 0.76f, Rgba(250, 250, 252));
}

// A key and what it does; returns the x after them.
float DrawHint(ImDrawList* draw, ImFont* bold, ImFont* body, float size, float x, float y,
               const char* key, const char* label) {
	draw->AddText(bold, size, {x, y}, Rgba(205, 210, 226), key);
	x += bold->CalcTextSizeA(size, FLT_MAX, 0.0f, key).x + size * 0.4f;
	draw->AddText(body, size, {x, y}, TEXT_DIM, label);
	return x + body->CalcTextSizeA(size, FLT_MAX, 0.0f, label).x + size * 1.3f;
}

} // namespace

void LoadCheatsPanelFonts(ImGuiIO& io) {
	const auto load = [&](std::initializer_list<const char*> paths) -> ImFont* {
		for (const char* path: paths) {
			std::error_code error;
			if (std::filesystem::is_regular_file(path, error)) {
				ImFontConfig config;
				config.Flags = ImFontFlags_NoLoadError;
				if (auto* font = io.Fonts->AddFontFromFileTTF(path, 0.0f, &config)) {
					return font;
				}
			}
		}
		return nullptr;
	};
	g_font_regular = load({"C:/Windows/Fonts/segoeui.ttf", "/System/Library/Fonts/SFNS.ttf",
	                       "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
	                       "/usr/share/fonts/TTF/DejaVuSans.ttf"});
	g_font_bold    = load({"C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/seguisb.ttf",
	                       "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
	                       "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"});
	if (g_font_bold == nullptr) {
		g_font_bold = g_font_regular;
	}
}

ImFont* OverlayFont(bool bold) {
	ImFont* font = bold ? g_font_bold : g_font_regular;
	return font != nullptr ? font : ImGui::GetFont();
}

void PrepareGlyphs(ImFont* font, float size) {
	auto* baked = font->GetFontBaked(size);
	if (baked == nullptr) {
		return;
	}
	for (ImWchar letter = ' '; letter <= '~'; letter++) {
		(void)baked->FindGlyph(letter);
	}
}

void PrepareCheatsGlyphs(vk::Extent2D extent) {
	const float scale = CardScale(extent);
	PrepareGlyphs(OverlayFont(true), TITLE_SIZE * scale);
	for (const bool bold: {false, true}) {
		PrepareGlyphs(OverlayFont(bold), TEXT_SIZE * scale);
		PrepareGlyphs(OverlayFont(bold), SMALL_SIZE * scale);
	}
}

bool CheatsPanelVisible() noexcept {
	return g_visible.load(std::memory_order_acquire);
}

void ToggleCheatsPanel() noexcept {
	SetVisible(!CheatsPanelVisible(), "F3");
}

bool CheatsPanelKey(int32_t sdl_keycode) noexcept {
	if (!CheatsPanelVisible()) {
		return false;
	}
	const auto key   = static_cast<SDL_Keycode>(sdl_keycode);
	const auto count = Loader::GamePatch::ListCheats().size();
	const auto pages = std::max<size_t>(1, (count + PageSize - 1) / PageSize);
	switch (key) {
		case SDLK_UP: Move(-1); return true;
		case SDLK_DOWN: Move(1); return true;
		case SDLK_RETURN:
		case SDLK_KP_ENTER:
		case SDLK_SPACE: ToggleCheat(g_selected.load(std::memory_order_acquire)); return true;
		case SDLK_PAGEDOWN: TurnPage(true); return true;
		case SDLK_PAGEUP: TurnPage(false); return true;
		default: break;
	}
	if (key < SDLK_0 || key > SDLK_9) {
		return false;
	}
	// 1-9 are the page's first nine cheats, 0 its tenth.
	const size_t slot  = key == SDLK_0 ? 9 : static_cast<size_t>(key - SDLK_1);
	const size_t index = std::min(g_page.load(std::memory_order_acquire), pages - 1) * PageSize + slot;
	if (index < count) {
		Select(index, count);
		ToggleCheat(index);
	}
	return true;
}

bool CheatsPanelGamepadButton(int button, bool down) noexcept {
	if (button < 0 || button >= SDL_GAMEPAD_BUTTON_COUNT) {
		return false;
	}
	{
		std::scoped_lock lock(g_pad_mutex);
		if (button == SDL_GAMEPAD_BUTTON_LEFT_STICK) g_l3 = down;
		if (button == SDL_GAMEPAD_BUTTON_RIGHT_STICK) g_r3 = down;
		if (g_l3 && g_r3) {
			if (g_combo_since == 0) {
				g_combo_since = SDL_GetTicks();
				g_combo_fired = false;
			}
		} else {
			g_combo_since = 0;
		}
	}
	const auto slot = static_cast<size_t>(button);
	if (!down) {
		// A release goes where its press went.
		const bool consumed = g_pad_consumed[slot];
		g_pad_consumed[slot] = false;
		return consumed;
	}
	if (!CheatsPanelVisible()) {
		return false;
	}
	bool consumed = true;
	switch (button) {
		case SDL_GAMEPAD_BUTTON_DPAD_UP: Move(-1); break;
		case SDL_GAMEPAD_BUTTON_DPAD_DOWN: Move(1); break;
		case SDL_GAMEPAD_BUTTON_DPAD_LEFT: TurnPage(false); break;
		case SDL_GAMEPAD_BUTTON_DPAD_RIGHT: TurnPage(true); break;
		case SDL_GAMEPAD_BUTTON_SOUTH: ToggleCheat(g_selected.load(std::memory_order_acquire)); break;
		case SDL_GAMEPAD_BUTTON_EAST: SetVisible(false, "Circle"); break;
		default: consumed = false; break;
	}
	g_pad_consumed[slot] = consumed;
	return consumed;
}

int CheatsPanelPoll() noexcept {
	std::scoped_lock lock(g_pad_mutex);
	if (g_combo_since == 0 || g_combo_fired) {
		return -1;
	}
	const auto held = SDL_GetTicks() - g_combo_since;
	if (held >= ComboHoldMs) {
		g_combo_fired = true;
		SetVisible(!CheatsPanelVisible(), "L3+R3");
		return -1;
	}
	return static_cast<int>(ComboHoldMs - held);
}

uint64_t CheatsPanelRevision() noexcept {
	return g_revision.load(std::memory_order_acquire) + Loader::GamePatch::CheatsRevision();
}

void DrawCheatsPanel(vk::Extent2D extent, float min_top) {
	if (!CheatsPanelVisible()) {
		return;
	}
	static bool logged = false;
	if (!logged) {
		logged = true;
		LOGF("Cheats panel: drawing at %ux%u\n", extent.width, extent.height);
	}
	const auto   list     = Loader::GamePatch::ListCheats();
	const auto   count    = list.size();
	const auto   pages    = std::max<size_t>(1, (count + PageSize - 1) / PageSize);
	const auto   page     = std::min(g_page.load(std::memory_order_acquire), pages - 1);
	const auto   selected = count == 0 ? 0 : std::min(g_selected.load(std::memory_order_acquire), count - 1);
	const size_t enabled  = static_cast<size_t>(
        std::count_if(list.begin(), list.end(), [](const auto& cheat) { return cheat.enabled; }));

	const float  scale    = CardScale(extent);
	ImFont*      body     = OverlayFont(false);
	ImFont*      bold     = OverlayFont(true);
	const float  title    = TITLE_SIZE * scale;
	const float  text     = TEXT_SIZE * scale;
	const float  small_text = SMALL_SIZE * scale;
	const float  pad      = 20.0f * scale;
	const float  margin   = 24.0f * scale;
	const float  row_h    = 44.0f * scale;
	const float  width    = std::min(500.0f * scale, static_cast<float>(extent.width) - margin * 2.0f);
	const size_t rows     = count == 0 ? 2 : std::min(PageSize, count - page * PageSize);
	const float  header_h = pad + title + small_text * 1.6f + pad * 0.6f;
	const float  footer_h = pad * 1.4f + small_text * 2.6f;
	const float  height   = header_h + static_cast<float>(rows) * row_h + footer_h;
	const float  top      = min_top + margin;

	// Ease switch knobs toward their cheat's state; keep repainting while they move.
	const uint64_t now  = SDL_GetTicks();
	const float    step = g_last_draw_ms == 0
	                          ? 1.0f
	                          : std::min(1.0f, static_cast<float>(now - g_last_draw_ms) / SwitchAnimMs);
	g_last_draw_ms      = now;
	bool animating      = false;
	for (size_t i = 0; i < std::min(count, g_knob.size()); i++) {
		const float target = list[i].enabled ? 1.0f : 0.0f;
		float&      knob   = g_knob[i];
		knob += std::clamp(target - knob, -step, step);
		animating = animating || std::abs(target - knob) > 0.001f;
	}
	if (animating) {
		Touch();
	}

	ImGui::SetNextWindowPos({margin, top}, ImGuiCond_Always);
	ImGui::SetNextWindowSize({width + 8.0f, height + 8.0f}, ImGuiCond_Always);
	constexpr ImGuiWindowFlags FLAGS =
	    ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoNav |
	    ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
	    ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoBackground;
	ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {0.0f, 0.0f});
	ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
	if (ImGui::Begin("##kyty_cheats_panel", nullptr, FLAGS)) {
		auto*        draw   = ImGui::GetWindowDrawList();
		const ImVec2 origin = ImGui::GetWindowPos();
		const ImVec2 end    = {origin.x + width, origin.y + height};
		const float  left   = origin.x + pad;
		const float  right  = end.x - pad;
		const auto   center = [](ImFont* font, float size, float height_in) {
			return (height_in - font->CalcTextSizeA(size, FLT_MAX, 0.0f, "Ag").y) * 0.5f;
		};
		draw->AddRectFilled({origin.x + 3.0f, origin.y + 5.0f}, {end.x + 3.0f, end.y + 5.0f},
		                    Rgba(0, 0, 0, 80), 18.0f * scale);
		draw->AddRectFilled(origin, end, CARD, 18.0f * scale);

		// Title with the count beside it, the game under it.
		draw->AddText(bold, title, {left, origin.y + pad}, TEXT_MAIN, "Cheats");
		char counter[48];
		std::snprintf(counter, sizeof(counter), "%zu of %zu on", enabled, count);
		const ImVec2 counter_size = bold->CalcTextSizeA(text, FLT_MAX, 0.0f, counter);
		draw->AddText(bold, text,
		              {right - counter_size.x, origin.y + pad + (title - counter_size.y) * 0.5f},
		              enabled != 0 ? ACCENT : TEXT_DIM, counter);
		const auto game = GameLine();
		draw->PushClipRect({left, origin.y}, {right, end.y}, true);
		draw->AddText(body, small_text, {left, origin.y + pad + title + small_text * 0.3f}, TEXT_DIM,
		              game.c_str());
		draw->PopClipRect();

		float y = origin.y + header_h;
		if (count == 0) {
			draw->AddText(bold, text, {left, y + center(bold, text, row_h)}, TEXT_MAIN,
			              "No cheats loaded for this game");
			draw->AddText(body, small_text, {left, y + row_h + center(body, small_text, row_h * 0.6f)},
			              TEXT_DIM, "Add them in the launcher's Cheats and patches dialog.");
		}
		for (size_t slot = 0; slot < rows && count != 0; slot++) {
			const auto  index = page * PageSize + slot;
			const auto& cheat = list[index];
			if (index == selected) {
				draw->AddRectFilled({origin.x + pad * 0.4f, y + 2.0f * scale},
				                    {end.x - pad * 0.4f, y + row_h - 2.0f * scale},
				                    Rgba(255, 255, 255, 28), 10.0f * scale);
			}
			// The number key that switches it.
			const char key_text[2] = {slot == 9 ? '0' : static_cast<char>('1' + slot), 0};
			draw->AddText(body, small_text, {left, y + center(body, small_text, row_h)}, TEXT_DIM, key_text);

			float name_right = right;
			if (cheat.usable) {
				const float switch_h = 22.0f * scale;
				const float knob =
				    index < g_knob.size() ? g_knob[index] : (cheat.enabled ? 1.0f : 0.0f);
				name_right = right - switch_h * 1.8f;
				DrawSwitch(draw, {name_right, y + (row_h - switch_h) * 0.5f}, switch_h, knob);
			} else {
				const char* note = "Not available";
				name_right       = right - body->CalcTextSizeA(small_text, FLT_MAX, 0.0f, note).x;
				draw->AddText(body, small_text, {name_right, y + center(body, small_text, row_h)}, TEXT_DIM,
				              note);
			}
			const float name_x = left + small_text * 1.6f;
			draw->PushClipRect({name_x, y}, {name_right - pad * 0.5f, y + row_h}, true);
			draw->AddText(index == selected ? bold : body, text,
			              {name_x, y + center(body, text, row_h)}, cheat.usable ? TEXT_MAIN : TEXT_DIM,
			              cheat.name.c_str());
			draw->PopClipRect();
			y += row_h;
		}

		// Keys for keyboard and controller.
		y = end.y - footer_h + pad * 0.4f;
		draw->AddLine({left, y}, {right, y}, Rgba(255, 255, 255, 28), 1.0f);
		y += pad * 0.4f;
		float x = left;
		x = DrawHint(draw, bold, body, small_text, x, y, "Up/Down", "select");
		x = DrawHint(draw, bold, body, small_text, x, y, "Enter", "switch");
		if (pages > 1) {
			char page_text[48];
			std::snprintf(page_text, sizeof(page_text), "page %zu of %zu", page + 1, pages);
			(void)DrawHint(draw, bold, body, small_text, x, y, "PgUp/PgDn", page_text);
		}
		y += small_text * 1.4f;
		x = left;
		x = DrawHint(draw, bold, body, small_text, x, y, "D-pad", "select");
		x = DrawHint(draw, bold, body, small_text, x, y, "Cross", "switch");
		(void)DrawHint(draw, bold, body, small_text, x, y, "F3 or hold L3+R3", "close");
	}
	ImGui::End();
	ImGui::PopStyleVar(2);
}

} // namespace Libs::Graphics
