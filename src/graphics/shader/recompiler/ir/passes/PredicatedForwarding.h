#pragma once

#include "graphics/shader/recompiler/ir/Block.h"

#include <cstdint>

namespace Libs::Graphics::ShaderRecompiler::IR {

// Removes the register round trips that EXEC predication leaves between lane-local float
// operations (BitCast -> Select(exec, new, old) -> BitCast), without changing any result a lane
// keeps. Returns the number of rewritten operands.
uint32_t ForwardPredicatedValues(const BlockList& blocks);

} // namespace Libs::Graphics::ShaderRecompiler::IR
