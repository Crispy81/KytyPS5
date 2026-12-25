#ifndef EMULATOR_SRC_GRAPHICS_PRESENTATION_CHEATSOVERLAY_H_
#define EMULATOR_SRC_GRAPHICS_PRESENTATION_CHEATSOVERLAY_H_

#include "graphics/host_gpu/vulkanCommon.h"

#include <cstdint>

struct ImFont;
struct ImGuiIO;

namespace Libs::Graphics {

// The in-game cheat panel: F3 or holding L3+R3 shows or hides it. While it shows, Up/Down or the
// D-pad select a cheat, Enter/Space or Cross switch it, 1-9 and 0 switch the cheats on the page,
// Page Up / Page Down or D-pad left/right turn pages, and Circle closes it.
// Loads the panel's fonts into the overlay's atlas (before its first frame).
void               LoadCheatsPanelFonts(ImGuiIO& io);
[[nodiscard]] bool CheatsPanelVisible() noexcept;
void               ToggleCheatsPanel() noexcept;
// Handles a key press while the panel shows; true when the key was the panel's.
bool CheatsPanelKey(int32_t sdl_keycode) noexcept;
// Handles a controller button (SDL_GamepadButton); true when the panel took it from the game.
bool CheatsPanelGamepadButton(int button, bool down) noexcept;
// Fires the L3+R3 hold; returns the milliseconds until it should be polled again, or -1.
int CheatsPanelPoll() noexcept;
// Changes when the panel needs a repaint.
[[nodiscard]] uint64_t CheatsPanelRevision() noexcept;
// The rest runs between ImGui::NewFrame() and ImGui::Render(), on the present thread.
// The panels' font; ImGui's own when the system has none of the expected ones.
[[nodiscard]] ImFont* OverlayFont(bool bold);
// Puts the font's basic letters of a size into the font texture.
void PrepareGlyphs(ImFont* font, float size);
void PrepareCheatsGlyphs(vk::Extent2D extent);
// `min_top`: where a bar along the top of the window ends.
void DrawCheatsPanel(vk::Extent2D extent, float min_top);

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_PRESENTATION_CHEATSOVERLAY_H_
