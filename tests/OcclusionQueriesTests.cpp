#include "graphics/host_gpu/renderer/occlusionQueries.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

namespace {
using namespace Libs::Graphics;

#define CHECK(condition)                                                                           \
	do {                                                                                           \
		if (!(condition)) {                                                                        \
			std::fprintf(stderr, "OcclusionQueriesTests:%d: %s\n", __LINE__, #condition);          \
			std::abort();                                                                          \
		}                                                                                          \
	} while (false)

using Results = std::array<uint64_t, OCCLUSION_QUERY_DBS * 2>;

// The samples a query passed, as ZPass predication sums them; -1 before every counter is written.
int64_t Passed(const Results& results) {
	int64_t samples = 0;
	for (uint32_t db = 0; db < OCCLUSION_QUERY_DBS; db++) {
		const auto begin = results[db * 2];
		const auto end   = results[db * 2 + 1];
		if ((begin & end & OCCLUSION_QUERY_READY) == 0) {
			return -1;
		}
		samples += static_cast<int64_t>(end - begin);
	}
	return samples;
}

void TestCounters() {
	Results results {};
	WriteZPassCounters(results.data(), 100, true);
	CHECK(Passed(results) == -1);
	WriteZPassCounters(results.data() + 1, 100, false);
	CHECK(Passed(results) == 0);
	WriteZPassCounters(results.data() + 1, 142, false);
	CHECK(Passed(results) == 42);
	CHECK(results[0] == (OCCLUSION_QUERY_READY | 100) && results[30] == OCCLUSION_QUERY_READY);

	// A begin clears the end a previous query wrote late, so the query is not ready until its own.
	WriteZPassCounters(results.data(), 142, true);
	CHECK(Passed(results) == -1);
	WriteZPassCounters(results.data() + 1, 150, false);
	CHECK(Passed(results) == 8);
}

std::vector<uint64_t> Applied(DeferredGuestWrites& writes) {
	std::vector<uint64_t> values;
	writes.Apply([&](const DeferredGuestWrites::Write& write) { values.push_back(write.value); });
	return values;
}

void TestDeferredWrites() {
	using Write = DeferredGuestWrites::Write;
	DeferredGuestWrites writes;
	CHECK(writes.Empty() && !writes.Outstanding());
	CHECK(!writes.Overlaps(0, 4096));

	const std::array<Write, 2> first {{{0x1000, 256, 1, false}, {0x2000, 4, 2, true}}};
	const std::array<Write, 1> second {{{0x2000, 8, 3, true}}};
	const auto                 a = writes.Issue(first, 7);
	const auto                 b = writes.Issue(second, 9);
	CHECK(writes.Outstanding() && writes.Tick() == 9 && writes.BatchesLeft() == 2);

	// Only the bytes themselves, whichever side the access starts on.
	CHECK(writes.Overlaps(0x10ff, 1) && !writes.Overlaps(0x1100, 0x100));
	CHECK(writes.Overlaps(0xff0, 0x11) && !writes.Overlaps(0xff0, 0x10));
	CHECK(writes.Overlaps(0x2004, 4) && !writes.Overlaps(0x2008, 4));
	CHECK(writes.Overlaps(0, UINT64_MAX));

	// The newest label's bytes, unless the newest write there is a counter or covers only a part.
	uint64_t value = 0;
	CHECK(writes.NewestLabel(0x2000, 4, &value) && value == 3);
	CHECK(writes.NewestLabel(0x2000, 8, &value) && value == 3);
	CHECK(writes.NewestLabel(0x2004, 4, &value) && value == 0);
	CHECK(!writes.NewestLabel(0x1000, 4, &value) && !writes.NewestLabel(0x3000, 4, &value));
	CHECK(!writes.NewestLabel(0x2004, 8, &value));
	CHECK(writes.MayOverlapCounters(0x10ff, 1) && !writes.MayOverlapCounters(0x1100, 0x2000));

	// Nothing is applied before it is stored, and then once and in order.
	CHECK(Applied(writes).empty());
	writes.Complete(a);
	CHECK((Applied(writes) == std::vector<uint64_t> {1, 2}));
	CHECK(!writes.Overlaps(0x1000, 256) && writes.Outstanding() && !writes.Empty());
	// The later label at the address is still to come.
	CHECK(writes.Overlaps(0x2000, 4));
	writes.Complete(b);
	CHECK(!writes.Outstanding() && !writes.Empty());
	CHECK((Applied(writes) == std::vector<uint64_t> {3}));
	CHECK(writes.Empty() && !writes.Overlaps(0x2000, 4));
	CHECK(!writes.NewestLabel(0x2000, 4, &value) && !writes.MayOverlapCounters(0x1000, 256));

	// Two threads: a wait returns with every batch stored.
	constexpr uint64_t count = 20000;
	uint64_t           stored = 0;
	uint64_t           last   = 0;
	for (uint64_t i = 0; i < count; i++) {
		const std::array<Write, 1> write {{{0x3000 + i * 8, 8, i, true}}};
		last = writes.Issue(write, i);
	}
	std::thread priority([&] {
		for (uint64_t batch = b + 1; batch <= last; batch++) {
			stored++;
			writes.Complete(batch);
		}
	});
	writes.Wait();
	CHECK(stored == count && Applied(writes).size() == count && writes.Empty());
	priority.join();
}
} // namespace

int main() {
	TestCounters();
	TestDeferredWrites();
	std::puts("Occlusion query tests passed");
}
