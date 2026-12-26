#include "loader/cheatWrites.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace Loader::GamePatch;

Write MakeWrite(uint64_t address, std::vector<uint8_t> off, std::vector<uint8_t> on) {
	Write write;
	write.source_address = address;
	write.off            = std::move(off);
	write.on             = std::move(on);
	return write;
}

Mod MakeMod(std::string name, std::vector<Write> writes) {
	Mod mod;
	mod.name    = std::move(name);
	mod.process = "eboot.bin";
	mod.writes  = std::move(writes);
	return mod;
}

// A master code: a jump at 0x1000 to code added at 0x2000.
Mod Master() {
	return MakeMod("Master", {MakeWrite(0x2000, {0, 0, 0, 0}, {0xeb, 0x0a, 0x90, 0xc3}),
	                          MakeWrite(0x1000, {0xc5, 0xfa, 0x11, 0x83, 0x7c},
	                                    {0xe9, 0xfb, 0x0f, 0x00, 0x00})});
}

TEST(CheatWrites, FindsTheCheatWhoseCodeIsEdited) {
	// The base may come after the cheat that edits it.
	std::vector<Mod> mods {MakeMod("Health", {MakeWrite(0x2000, {0xeb, 0x0a}, {0x75, 0x0a})}),
	                       Master(),
	                       MakeMod("Other", {MakeWrite(0x3000, {0xeb, 0x0a}, {0x75, 0x0a})})};
	FindBases(&mods);
	EXPECT_EQ(mods[0].base, "Master");
	EXPECT_TRUE(mods[0].writes[0].in_base);
	EXPECT_EQ(mods[1].base, "");
	EXPECT_FALSE(mods[1].writes[0].in_base);
	EXPECT_EQ(mods[2].base, "");
	EXPECT_FALSE(mods[2].writes[0].in_base);
}

TEST(CheatWrites, RejectsOtherBytesOverrunsAndOtherExecutables) {
	auto other_process    = MakeMod("Process", {MakeWrite(0x2000, {0xeb, 0x0a}, {0x75, 0x0a})});
	other_process.process = "other.bin";
	std::vector<Mod> mods {Master(),
	                       MakeMod("Bytes", {MakeWrite(0x2000, {0xeb, 0x0b}, {0x75, 0x0a})}),
	                       MakeMod("Overrun", {MakeWrite(0x2003, {0xc3, 0x01}, {0x90, 0x90})}),
	                       MakeMod("Before", {MakeWrite(0x1fff, {0x01, 0xeb}, {0x90, 0x90})}),
	                       other_process};
	FindBases(&mods);
	for (const auto& mod: mods) {
		EXPECT_EQ(mod.base, "") << mod.name;
	}
}

TEST(CheatWrites, KeepsOnlyCodeThatIsJumpedTo) {
	const auto master = Master();
	EXPECT_TRUE(IsJumpTarget(master, master.writes[0]));
	EXPECT_FALSE(IsJumpTarget(master, master.writes[1]));

	// A value that is zero in the game must be put back when the cheat goes off.
	const auto value = MakeMod("Value", {MakeWrite(0x2000, {0}, {1})});
	EXPECT_FALSE(IsJumpTarget(value, value.writes[0]));
}

TEST(CheatWrites, FollowsBackwardJumps) {
	// jmp from 0x3000 back to 0x2000: 0x2000 - 0x3005 = -0x1005.
	const auto mod =
	    MakeMod("Back", {MakeWrite(0x2000, {0, 0}, {0x90, 0xc3}),
	                     MakeWrite(0x3000, {1, 2, 3, 4, 5}, {0xe9, 0xfb, 0xef, 0xff, 0xff})});
	EXPECT_TRUE(IsJumpTarget(mod, mod.writes[0]));
}

} // namespace
