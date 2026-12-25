#include "common/copyPool.h"

#include "common/hostProfile.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <thread>

namespace Common::CopyPool {

namespace {

// Below this, waking the helpers costs more than they save.
constexpr uint64_t MinSize   = uint64_t {2} << 20u;
constexpr uint64_t PartBytes = uint64_t {512} << 10u;

struct Pool {
	std::mutex use; // Held by the caller whose copy runs.

	std::mutex                                      mutex; // job, generation and working.
	std::condition_variable                         wake;
	std::condition_variable                         done;
	const std::function<bool(uint64_t, uint64_t)>* job        = nullptr;
	uint64_t                                        size       = 0;
	uint64_t                                        generation = 0;
	uint32_t                                        working    = 0;

	std::atomic<uint64_t> next {0};
	std::atomic<bool>     ok {true};

	Pool() {
		const auto threads = std::clamp(std::thread::hardware_concurrency() / 4u, 1u, 3u);
		for (uint32_t i = 0; i < threads; i++) {
			std::thread([this] { Help(); }).detach();
		}
	}

	void Work(const std::function<bool(uint64_t, uint64_t)>& part, uint64_t bytes) {
		for (;;) {
			const auto offset = next.fetch_add(PartBytes, std::memory_order_relaxed);
			if (offset >= bytes) {
				return;
			}
			if (!part(offset, std::min(PartBytes, bytes - offset))) {
				ok.store(false, std::memory_order_relaxed);
			}
		}
	}

	[[noreturn]] void Help() {
		HostProfile::g_muted = true;
		uint64_t         seen = 0;
		std::unique_lock lock(mutex);
		for (;;) {
			wake.wait(lock, [&] { return job != nullptr && generation != seen; });
			seen              = generation;
			const auto* part  = job;
			const auto  bytes = size;
			working++;
			lock.unlock();
			Work(*part, bytes);
			lock.lock();
			if (--working == 0) {
				done.notify_one();
			}
		}
	}
};

// Never destroyed: the helpers wait in it until the process ends.
Pool& GetPool() {
	static auto* pool = new Pool;
	return *pool;
}

} // namespace

bool Enabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_PARALLEL_COPY");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}

bool Run(uint64_t size, const std::function<bool(uint64_t, uint64_t)>& part) {
	if (size < MinSize || !Enabled()) {
		return part(0, size);
	}
	auto&            pool = GetPool();
	std::unique_lock use(pool.use, std::try_to_lock);
	if (!use.owns_lock()) {
		return part(0, size);
	}
	{
		std::scoped_lock lock(pool.mutex);
		pool.job  = &part;
		pool.size = size;
		pool.next.store(0, std::memory_order_relaxed);
		pool.ok.store(true, std::memory_order_relaxed);
		pool.generation++;
	}
	pool.wake.notify_all();
	pool.Work(part, size);
	// A helper that has not started by now stays out; the others finish their part.
	std::unique_lock lock(pool.mutex);
	pool.job = nullptr;
	pool.done.wait(lock, [&] { return pool.working == 0; });
	return pool.ok.load(std::memory_order_relaxed);
}

} // namespace Common::CopyPool
