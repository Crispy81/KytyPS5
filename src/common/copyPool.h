#ifndef KYTY_COMMON_COPYPOOL_H_
#define KYTY_COMMON_COPYPOOL_H_

#include <cstdint>
#include <functional>

// KYTY_PARALLEL_COPY=1: a few standing helper threads share large memory copies with the thread
// that asks for them.
namespace Common::CopyPool {

[[nodiscard]] bool Enabled();
// Calls part(offset, bytes) for consecutive parts of [0, size), on the caller and the helpers at
// once, and returns when all are done: true when every call returned true. Small sizes, and calls
// while another one runs, take one call on the caller's thread. `part` must be safe to call from
// several threads and must not call Run.
bool Run(uint64_t size, const std::function<bool(uint64_t, uint64_t)>& part);

} // namespace Common::CopyPool

#endif // KYTY_COMMON_COPYPOOL_H_
