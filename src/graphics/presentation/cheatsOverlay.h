#ifndef EMULATOR_SRC_GRAPHICS_PRESENTATION_CHEATSOVERLAY_H_
#define EMULATOR_SRC_GRAPHICS_PRESENTATION_CHEATSOVERLAY_H_

#include "graphics/host_gpu/vulkanCommon.h"

#include <cstdint>

namespace Libs::Graphics {

// The in-game cheat panel: F3 shows or hides it; while it shows, 1-9 and 0 switch the cheats on
// its page and Page Up / Page Down turn pages.
[[nodiscard]] bool CheatsPanelVisible() noexcept;
void               ToggleCheatsPanel() noexcept;
// Handles a key press while the panel shows; true when the key was the panel's.
bool CheatsPanelKey(int32_t sdl_keycode) noexcept;
// Changes when the panel needs a repaint.
[[nodiscard]] uint64_t CheatsPanelRevision() noexcept;
// Between ImGui::NewFrame() and ImGui::Render(), on the present thread.
void DrawCheatsPanel(vk::Extent2D extent);

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_PRESENTATION_CHEATSOVERLAY_H_
