#ifndef KYTY_GRAPHICS_HOST_GPU_RENDERER_CACHE_TRACE_CAPTURE_H_
#define KYTY_GRAPHICS_HOST_GPU_RENDERER_CACHE_TRACE_CAPTURE_H_

#include "graphics/host_gpu/vulkanCommon.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

// Full frame capture during an F9 / KYTY_TRACE_AT trace: a PNG of every colour and depth target
// each time a draw or dispatch changes it, the decoded code of every shader used, and an index
// tying them to the log's TraceDraw lines. On whenever a trace runs (KYTY_CAPTURE=0 turns it
// off); files go to KYTY_CAPTURE_DIR (default "_capture").
namespace Libs::Graphics::TraceCapture {

[[nodiscard]] bool Enabled() noexcept;

// Called when a trace is armed: starts a new numbered trace folder and resets the file cap.
void BeginTrace() noexcept;

// With the capture on, images are pictured when a pass that wrote them ends; KYTY_CAPTURE_EVERY=1
// (or <from>-<to>, work numbers) pictures them after every draw and dispatch instead.
[[nodiscard]] bool EveryWork(uint32_t seq) noexcept;
// KYTY_CAPTURE_SHADERS=<hex hash>[,...]: also pictures after every work using those shaders.
[[nodiscard]] bool ShaderWanted(uint64_t shader, uint64_t secondary) noexcept;
// KYTY_CAPTURE_ONLY=1 with KYTY_CAPTURE_SHADERS: no pictures of other works.
[[nodiscard]] bool OnlyChosenShaders() noexcept;

// Whether the image format is one the capture can turn into a picture.
[[nodiscard]] bool FormatSupported(vk::Format format, bool depth) noexcept;

// Bytes of readback in flight; snapshots are skipped past the budget so a trace cannot exhaust
// memory. Release is called once the readback has been consumed.
[[nodiscard]] bool Reserve(uint64_t bytes) noexcept;
void               Release(uint64_t bytes) noexcept;

// Queues one readback to be written as a PNG (when it changed since the image's last picture).
void Image(std::string label, uint64_t frame, uint32_t id, uint64_t address, vk::Format format,
           uint32_t width, uint32_t height, bool depth, const uint8_t* data, uint64_t size);

// KYTY_CAPTURE_BUFFERS=<max bytes> with KYTY_CAPTURE_SHADERS: every buffer the chosen shaders
// bind, up to that size, is written to trace<N>/buffers (once per content) with an index line.
// SetWorkShaders names the draw or dispatch whose buffers are being bound.
void               SetWorkShaders(uint64_t shader, uint64_t secondary) noexcept;
[[nodiscard]] bool WorkChosen() noexcept;
[[nodiscard]] uint64_t BufferDumpLimit() noexcept;
[[nodiscard]] std::pair<uint64_t, uint64_t> WorkShaders() noexcept;
// A file of bytes as they are, in the trace's folder.
void RawFile(std::string name, const uint8_t* data, uint64_t size);
void Buffer(uint64_t address, std::vector<uint8_t> data, bool gpu, std::pair<uint64_t, uint64_t> work);

// True the first time a shader is seen in this run.
[[nodiscard]] bool WantShader(int stage, uint64_t hash);
void               Shader(const char* stage, uint64_t hash, std::string text);

} // namespace Libs::Graphics::TraceCapture

#endif
