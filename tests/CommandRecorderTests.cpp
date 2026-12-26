#include "graphics/host_gpu/renderer/commandRecorder.h"

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <span>
#include <thread>
#include <vector>

namespace {

using Libs::Graphics::CommandRecorder;

TEST(CommandRecorder, RunsEveryCommandInOrder) {
	CommandRecorder       recorder;
	std::vector<uint32_t> seen;
	auto* const           out = &seen;
	for (uint32_t i = 0; i < 100000; i++) {
		recorder.Push([=](vk::CommandBuffer) { out->push_back(i); });
	}
	EXPECT_TRUE(recorder.Recording());
	recorder.Drain();
	EXPECT_FALSE(recorder.Recording());
	ASSERT_EQ(seen.size(), 100000u);
	for (uint32_t i = 0; i < seen.size(); i++) {
		ASSERT_EQ(seen[i], i);
	}
}

// A small ring wraps and fills up all the time; the copies must stay whole until they are read.
TEST(CommandRecorder, KeepsCopiesUntilTheirCommandRan) {
	CommandRecorder recorder(uint64_t {1} << 16u);
	uint64_t        errors = 0;
	uint64_t        items  = 0;
	uint64_t        expected = 0;
	auto* const     wrong  = &errors;
	auto* const     total  = &items;
	for (uint32_t i = 0; i < 50000; i++) {
		const uint32_t        first_count  = i % 97u;
		const uint32_t        second_count = 1u + i % 61u;
		std::vector<uint32_t> first(first_count, i);
		std::vector<uint64_t> second(second_count, ~uint64_t {i});
		const auto* const     a = recorder.Copy(first.data(), first.size());
		const auto* const     b = recorder.Copy(std::span<const uint64_t>(second));
		recorder.Push([=](vk::CommandBuffer) {
			for (uint32_t n = 0; n < first_count; n++) {
				*wrong += a[n] != i ? 1u : 0u;
			}
			for (uint32_t n = 0; n < second_count; n++) {
				*wrong += b[n] != ~uint64_t {i} ? 1u : 0u;
			}
			*total += first_count + second_count;
		});
		expected += first_count + second_count;
		if (i % 1009u == 0) {
			recorder.Drain();
			ASSERT_EQ(items, expected);
		}
	}
	recorder.Drain();
	EXPECT_EQ(errors, 0u);
	EXPECT_EQ(items, expected);
}

// Each command gets the target pushed last before it, also when all of them are queued at once.
TEST(CommandRecorder, ChangesTargetInTheQueue) {
	CommandRecorder recorder;
	const auto      target = [](uint64_t number) {
		return vk::CommandBuffer(reinterpret_cast<VkCommandBuffer>(static_cast<uintptr_t>(number)));
	};
	uint32_t    wrong = 0;
	auto* const out   = &wrong;
	for (uint64_t i = 1; i <= 10000; i++) {
		const auto wanted = target(i * 16u);
		recorder.PushTarget(wanted);
		recorder.Push([=](vk::CommandBuffer to) { *out += to != wanted ? 1u : 0u; });
		recorder.Push([=](vk::CommandBuffer to) { *out += to != wanted ? 1u : 0u; });
	}
	recorder.Drain();
	EXPECT_EQ(wrong, 0u);
}

TEST(CommandRecorder, WakesAfterSleeping) {
	CommandRecorder recorder;
	uint32_t        runs = 0;
	auto* const     out  = &runs;
	for (uint32_t i = 0; i < 200; i++) {
		// Around the time the thread goes to sleep, and well past it.
		std::this_thread::sleep_for(std::chrono::microseconds(i % 2u == 0 ? 90 : 2000));
		recorder.Push([=](vk::CommandBuffer) { ++*out; });
		recorder.Drain();
		ASSERT_EQ(runs, i + 1u);
	}
}

TEST(CommandRecorder, FinishesOnDestruction) {
	uint32_t    runs = 0;
	auto* const out  = &runs;
	{
		CommandRecorder recorder;
		for (uint32_t i = 0; i < 100; i++) {
			recorder.Push([=](vk::CommandBuffer) { ++*out; });
		}
	}
	EXPECT_EQ(runs, 100u);
}

} // namespace

int main(int argc, char** argv) {
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
