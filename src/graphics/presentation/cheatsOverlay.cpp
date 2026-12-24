#include "graphics/presentation/cheatsOverlay.h"

#include "common/logging/log.h"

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

// A pill switch whose knob sits at `knob` (0 off, 1 on).
void DrawSwitch(ImDrawList* draw, ImVec2 pos, float height, float knob, bool usable) {
	const float width  = height * 1.9f;
	const float radius = height * 0.5f;
	ImU32       bg     = Rgba(92, 52, 58);
	if (usable) {
		const auto mix = [&](int a, int b) { return static_cast<int>(static_cast<float>(a) + static_cast<float>(b - a) * knob); };
		bg = Rgba(mix(70, 46), mix(74, 204), mix(88, 113));
	}
	draw->AddRectFilled(pos, {pos.x + width, pos.y + height}, bg, radius);
	const float cx = pos.x + radius + (width - height) * knob;
	const float cy = pos.y + radius;
	draw->AddCircleFilled({cx + 1.0f, cy + 1.5f}, radius - 3.0f, Rgba(0, 0, 0, 70));
	draw->AddCircleFilled({cx, cy}, radius - 3.0f,
	                      usable ? Rgba(250, 250, 252) : Rgba(160, 120, 125));
}

// A rounded key badge followed by its label; returns the x after it.
float DrawHint(ImDrawList* draw, ImFont* font, float size, float x, float y, const char* key,
               const char* label, ImU32 key_bg) {
	const float  text     = size * 0.8f;
	const ImVec2 key_size = font->CalcTextSizeA(text, FLT_MAX, 0.0f, key);
	const float  pad      = size * 0.35f;
	draw->AddRectFilled({x, y}, {x + key_size.x + pad * 2.0f, y + size * 1.2f}, key_bg, size * 0.3f);
	draw->AddText(font, text, {x + pad, y + (size * 1.2f - key_size.y) * 0.5f}, Rgba(255, 255, 255),
	              key);
	x += key_size.x + pad * 2.0f + size * 0.3f;
	draw->AddText(font, text, {x, y + (size * 1.2f - key_size.y) * 0.5f}, Rgba(170, 176, 196),
	              label);
	return x + font->CalcTextSizeA(text, FLT_MAX, 0.0f, label).x + size * 0.8f;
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

void DrawCheatsPanel(vk::Extent2D extent) {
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

	const float  scale    = std::clamp(static_cast<float>(extent.height) / 1080.0f, 0.75f, 1.6f);
	ImFont*      body     = g_font_regular != nullptr ? g_font_regular : ImGui::GetFont();
	ImFont*      bold     = g_font_bold != nullptr ? g_font_bold : body;
	const float  text     = 19.0f * scale;
	const float  title    = 26.0f * scale;
	const float  pad      = 16.0f * scale;
	const float  row_h    = 38.0f * scale;
	const float  width    = 540.0f * scale;
	const size_t rows     = count == 0 ? 2 : std::min(PageSize, count - page * PageSize);
	const float  header_h = title + text + pad * 1.6f;
	const float  footer_h = text * 1.2f * 2.0f + pad * 1.6f;
	const float  height   = header_h + static_cast<float>(rows) * row_h + pad + footer_h;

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

	ImGui::SetNextWindowPos({pad, pad}, ImGuiCond_Always);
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
		const float  radius = 14.0f * scale;

		// Card: shadow, body, violet header with a blue accent line, border.
		draw->AddRectFilled({origin.x + 4.0f, origin.y + 6.0f}, {end.x + 4.0f, end.y + 6.0f},
		                    Rgba(0, 0, 0, 90), radius);
		draw->AddRectFilled(origin, end, Rgba(18, 20, 30, 238), radius);
		draw->AddRectFilled(origin, {end.x, origin.y + header_h}, Rgba(88, 56, 200, 245), radius,
		                    ImDrawFlags_RoundCornersTop);
		draw->AddRectFilledMultiColor({origin.x, origin.y + header_h - 3.0f * scale},
		                              {end.x, origin.y + header_h}, Rgba(160, 90, 255),
		                              Rgba(40, 160, 255), Rgba(40, 160, 255), Rgba(160, 90, 255));
		draw->AddRect(origin, end, Rgba(130, 110, 255, 170), radius, 0, 1.5f * scale);

		draw->AddText(bold, title, {origin.x + pad, origin.y + pad * 0.6f}, Rgba(255, 255, 255),
		              "CHEATS");
		const auto game = GameLine();
		draw->AddText(body, text * 0.85f, {origin.x + pad, origin.y + pad * 0.6f + title * 1.1f},
		              Rgba(225, 228, 255, 235), game.c_str());
		// Counter pill.
		char counter[32];
		std::snprintf(counter, sizeof(counter), "%zu / %zu ON", enabled, count);
		const ImVec2 counter_size = bold->CalcTextSizeA(text * 0.85f, FLT_MAX, 0.0f, counter);
		const ImVec2 pill_min = {end.x - pad * 2.0f - counter_size.x, origin.y + pad * 0.7f};
		const ImVec2 pill_max = {end.x - pad, pill_min.y + counter_size.y + pad * 0.5f};
		draw->AddRectFilled(pill_min, pill_max,
		                    enabled != 0 ? Rgba(46, 204, 113, 235) : Rgba(0, 0, 0, 90), 99.0f);
		draw->AddText(bold, text * 0.85f, {pill_min.x + pad * 0.5f, pill_min.y + pad * 0.25f},
		              Rgba(255, 255, 255), counter);

		float y = origin.y + header_h + pad * 0.5f;
		if (count == 0) {
			draw->AddText(bold, text, {origin.x + pad, y + pad * 0.3f}, Rgba(255, 196, 87),
			              "No cheats loaded for this game.");
			draw->AddText(body, text * 0.9f, {origin.x + pad, y + row_h}, Rgba(170, 176, 196),
			              "Add them in the launcher's Cheats and patches dialog.");
		}
		for (size_t slot = 0; slot < rows && count != 0; slot++) {
			const auto   index   = page * PageSize + slot;
			const auto&  cheat   = list[index];
			const float  inner_h = row_h - 4.0f * scale;
			const ImVec2 row_min = {origin.x + pad * 0.5f, y};
			const ImVec2 row_max = {end.x - pad * 0.5f, y + inner_h};
			if (index == selected) {
				draw->AddRectFilled(row_min, row_max, Rgba(80, 90, 255, 60), 8.0f * scale);
				draw->AddRect(row_min, row_max, Rgba(130, 140, 255, 210), 8.0f * scale, 0, 1.5f * scale);
			} else if (slot % 2 == 1) {
				draw->AddRectFilled(row_min, row_max, Rgba(255, 255, 255, 10), 8.0f * scale);
			}
			// Number key badge.
			const char   key_text[2] = {slot == 9 ? '0' : static_cast<char>('1' + slot), 0};
			const float  badge       = inner_h * 0.68f;
			const ImVec2 badge_min   = {row_min.x + pad * 0.5f, y + (inner_h - badge) * 0.5f};
			draw->AddRectFilled(badge_min, {badge_min.x + badge, badge_min.y + badge},
			                    index == selected ? Rgba(110, 120, 255, 200) : Rgba(255, 255, 255, 26),
			                    6.0f * scale);
			const ImVec2 key_size = bold->CalcTextSizeA(text * 0.8f, FLT_MAX, 0.0f, key_text);
			draw->AddText(bold, text * 0.8f,
			              {badge_min.x + (badge - key_size.x) * 0.5f, badge_min.y + (badge - key_size.y) * 0.5f},
			              Rgba(230, 232, 245), key_text);
			// Name, clipped before the state label.
			const ImU32 name_color = !cheat.usable  ? Rgba(140, 140, 150)
			                         : cheat.enabled ? Rgba(255, 255, 255)
			                                         : Rgba(205, 210, 226);
			const float  switch_h   = inner_h * 0.62f;
			const float  switch_w   = switch_h * 1.9f;
			const float  switch_x   = end.x - pad - switch_w;
			const char*  state      = !cheat.usable ? "N/A" : cheat.enabled ? "ON" : "OFF";
			const ImVec2 state_size = bold->CalcTextSizeA(text * 0.8f, FLT_MAX, 0.0f, "OFF");
			const float  state_x    = switch_x - pad * 0.5f - state_size.x;
			const float  name_x     = badge_min.x + badge + pad * 0.6f;
			ImFont*      name_font  = cheat.enabled ? bold : body;
			const float  name_y     = y + (inner_h - name_font->CalcTextSizeA(text, FLT_MAX, 0.0f, "Ag").y) * 0.5f;
			draw->PushClipRect({name_x, y}, {state_x - pad * 0.4f, y + inner_h}, true);
			draw->AddText(name_font, text, {name_x, name_y}, name_color, cheat.name.c_str());
			draw->PopClipRect();
			const ImU32 state_color = !cheat.usable  ? Rgba(255, 107, 107)
			                          : cheat.enabled ? Rgba(46, 204, 113)
			                                          : Rgba(140, 146, 166);
			draw->AddText(bold, text * 0.8f, {state_x, y + (inner_h - state_size.y) * 0.5f},
			              state_color, state);
			const float knob = index < g_knob.size() ? g_knob[index] : (cheat.enabled ? 1.0f : 0.0f);
			DrawSwitch(draw, {switch_x, y + (inner_h - switch_h) * 0.5f}, switch_h, knob, cheat.usable);
			y += row_h;
		}

		// Footer: key hints for keyboard and controller.
		y = end.y - footer_h + pad * 0.5f;
		draw->AddLine({origin.x + pad, y - pad * 0.3f}, {end.x - pad, y - pad * 0.3f},
		              Rgba(255, 255, 255, 30), 1.0f);
		float x = origin.x + pad;
		x = DrawHint(draw, body, text, x, y, "Up/Down", "select", Rgba(80, 90, 255, 210));
		x = DrawHint(draw, body, text, x, y, "Enter", "toggle", Rgba(40, 150, 95, 230));
		if (pages > 1) {
			char page_text[32];
			std::snprintf(page_text, sizeof(page_text), "page %zu/%zu", page + 1, pages);
			(void)DrawHint(draw, body, text, x, y, "PgUp/PgDn", page_text, Rgba(180, 110, 40, 230));
		}
		y += text * 1.2f + pad * 0.4f;
		x = origin.x + pad;
		x = DrawHint(draw, body, text, x, y, "D-pad", "select", Rgba(80, 90, 255, 210));
		x = DrawHint(draw, body, text, x, y, "Cross", "toggle", Rgba(40, 150, 95, 230));
		(void)DrawHint(draw, body, text, x, y, "F3 / hold L3+R3", "close", Rgba(200, 70, 90, 230));
	}
	ImGui::End();
	ImGui::PopStyleVar(2);
}

} // namespace Libs::Graphics
