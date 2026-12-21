#include "common/archive.h"
#include "common/pkgArchive.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

constexpr uint64_t kOuterBlock = 0x10000;
constexpr uint64_t kMountSize  = 0x40000;

void PutLe(std::vector<uint8_t> &b, size_t off, uint64_t value, size_t size) {
	for (size_t i = 0; i < size; i++) {
		b[off + i] = static_cast<uint8_t>(value >> (8 * i));
	}
}

void PutBe32(std::vector<uint8_t> &b, size_t off, uint32_t value) {
	b[off + 0] = static_cast<uint8_t>(value >> 24);
	b[off + 1] = static_cast<uint8_t>(value >> 16);
	b[off + 2] = static_cast<uint8_t>(value >> 8);
	b[off + 3] = static_cast<uint8_t>(value);
}

size_t PutDirent(std::vector<uint8_t> &b, size_t off, uint32_t ino, int32_t type,
                 const std::string &name) {
	const auto nlen = static_cast<int32_t>(name.size());
	const auto esz  = ((nlen + 17 + 7) / 8) * 8;
	PutLe(b, off + 0, ino, 4);
	PutLe(b, off + 4, static_cast<uint32_t>(type), 4);
	PutLe(b, off + 8, static_cast<uint32_t>(nlen), 4);
	PutLe(b, off + 12, static_cast<uint32_t>(esz), 4);
	std::memcpy(b.data() + off + 16, name.data(), name.size());
	return off + static_cast<size_t>(esz);
}

void PutNapsCblock(std::vector<uint8_t> &b, size_t off, uint64_t value) {
	for (size_t i = 0; i < 8; i++) {
		b[off + i] = static_cast<uint8_t>(value >> (8 * i));
	}
	b[off + 8] = 0;
}

std::vector<uint8_t> BuildInnerImage(const std::string &file_content) {
	std::vector<uint8_t> image(kMountSize, 0);

	// Inner PFS superblock (block 0): PPR direct offsets mode, inodes at block 1.
	PutLe(image, 0x00, 2, 8);
	PutLe(image, 0x08, 20130315, 8);
	PutLe(image, 0x1c, 0x18, 2);
	PutLe(image, 0x20, kOuterBlock, 4);
	PutLe(image, 0x30, 3, 8);
	PutLe(image, 0x38, 4, 8);
	PutLe(image, 0x40, 1, 8);
	PutLe(image, 0xd8, 1, 8);

	// PPR inodes (0xA8 bytes each): root dir, Runtime dir, file.
	const auto put_inode = [&](size_t off, uint16_t mode, uint64_t size, uint64_t data_offset) {
		PutLe(image, off + 0x00, mode, 2);
		PutLe(image, off + 0x08, size, 8);
		PutLe(image, off + 0x60, data_offset, 8);
	};
	put_inode(0x10000 + 0 * 0xa8, 0x416d, 0x1000, 0x20000);
	put_inode(0x10000 + 1 * 0xa8, 0x416d, 0x1000, 0x30000);
	put_inode(0x10000 + 2 * 0xa8, 0x816d, file_content.size(), 0x30100);

	auto pos = PutDirent(image, 0x20000, 1, 3, "Runtime");
	(void) pos;
	PutDirent(image, 0x30000, 2, 2, "PackageDefinition.txt");
	if (!file_content.empty()) {
		std::memcpy(image.data() + 0x30100, file_content.data(), file_content.size());
	}
	return image;
}

std::vector<uint8_t> BuildNaps() {
	// One raw stored span covering the whole inner image (0x40000 bytes).
	std::vector<uint8_t> b(72, 0);
	const uint64_t w0 = (1ULL) | (2ULL << 24) | (1ULL << 32); // files=2, Kraken, ublocks=1
	const uint64_t w1 = (1ULL << 24);                         // outer=0, cbi=3
	PutLe(b, 0, w0, 8);
	PutLe(b, 8, w1, 8);
	// fidx: offset 0 and offset 0x40000.
	PutLe(b, 16, 0, 5);
	b[21] = 0;
	PutLe(b, 22, kMountSize, 5);
	b[27] = 0;
	// u2c: base 0, first delta 2 (covers run-base and the block entry).
	b[28] = 0;
	b[29] = 0;
	b[30] = 0;
	b[31] = 2;
	// CblockInfo at align8(16 + 12 + 10) = 40: RUN base, raw block, terminal.
	PutNapsCblock(b, 40 + 0 * 9, 1ULL << 18);
	PutNapsCblock(b, 40 + 1 * 9, 0);
	PutNapsCblock(b, 40 + 2 * 9, 1ULL << 19);
	return b;
}

std::vector<uint8_t> BuildCnt(const std::string &param) {
	const std::string names("\0param.json\0", 12);
	const size_t      table_off = 0x60;
	const size_t      names_off = table_off + 2 * 0x20;
	const size_t      param_off = names_off + names.size();
	std::vector<uint8_t> b(param_off + param.size(), 0);
	b[0] = 0x7f;
	b[1] = 'C';
	b[2] = 'N';
	b[3] = 'T';
	PutBe32(b, 0x10, 2);
	PutBe32(b, 0x18, static_cast<uint32_t>(table_off));
	// Entry 0: ENTRY_NAMES (0x0200).
	PutBe32(b, table_off + 0x00, 0x0200);
	PutBe32(b, table_off + 0x10, static_cast<uint32_t>(names_off));
	PutBe32(b, table_off + 0x14, static_cast<uint32_t>(names.size()));
	// Entry 1: param.json (0x2000).
	PutBe32(b, table_off + 0x20 + 0x00, 0x2000);
	PutBe32(b, table_off + 0x20 + 0x04, 1);
	PutBe32(b, table_off + 0x20 + 0x10, static_cast<uint32_t>(param_off));
	PutBe32(b, table_off + 0x20 + 0x14, static_cast<uint32_t>(param.size()));
	std::memcpy(b.data() + names_off, names.data(), names.size());
	std::memcpy(b.data() + param_off, param.data(), param.size());
	return b;
}

std::vector<uint8_t> BuildPackage(const std::string &inner_content,
                                  const std::string &param) {
	const auto inner = BuildInnerImage(inner_content);
	const auto naps  = BuildNaps();
	const auto cnt   = BuildCnt(param);
	const auto pfs_off = kOuterBlock;
	const auto pfs_size = 8 * kOuterBlock;
	const auto cnt_off  = pfs_off + pfs_size;
	std::vector<uint8_t> b(cnt_off + cnt.size(), 0);

	// FIH header.
	b[0] = 0x7f;
	b[1] = 'F';
	b[2] = 'I';
	b[3] = 'H';
	b[5] = 0x00;
	PutLe(b, 0x10, pfs_off, 8);
	PutLe(b, 0x18, pfs_size, 8);
	PutLe(b, 0x20, pfs_off, 8);
	PutLe(b, 0x58, cnt_off, 8);

	// Outer superblock at outer block 0: plaintext/no-auth, signed 32-bit inodes.
	PutLe(b, pfs_off + 0x00, 2, 8);
	PutLe(b, pfs_off + 0x08, 20130315, 8);
	PutLe(b, pfs_off + 0x1c, 0x0d, 2);
	PutLe(b, pfs_off + 0x20, kOuterBlock, 4);
	PutLe(b, pfs_off + 0x30, 3, 8);
	PutLe(b, pfs_off + 0x40, 1, 8);
	PutLe(b, pfs_off + 0xd8, 1, 8);
	std::memcpy(b.data() + pfs_off + 0x370, "PPRPLAIN-NOAUTH!", 16);

	// Outer S32 inodes at block 1.
	const auto put_outer_inode = [&](size_t off, uint16_t mode, uint64_t size, uint32_t block) {
		PutLe(b, off + 0x00, mode, 2);
		PutLe(b, off + 0x08, size, 8);
		PutLe(b, off + 0x60, 1, 4);
		PutLe(b, off + 0x84, block, 4);
	};
	const auto inodes = pfs_off + kOuterBlock;
	put_outer_inode(inodes + 0 * 0x2c8, 0x416d, kOuterBlock, 2);
	put_outer_inode(inodes + 1 * 0x2c8, 0x816d, inner.size(), 3);
	put_outer_inode(inodes + 2 * 0x2c8, 0x816d, naps.size(), 7);

	// Outer root directory at block 2.
	auto dpos = PutDirent(b, pfs_off + 2 * kOuterBlock, 1, 2, "pfs_image.dat");
	PutDirent(b, dpos, 2, 2, "naps_pkg_layout.dat");

	std::memcpy(b.data() + pfs_off + 3 * kOuterBlock, inner.data(), inner.size());
	std::memcpy(b.data() + pfs_off + 7 * kOuterBlock, naps.data(), naps.size());
	std::memcpy(b.data() + cnt_off, cnt.data(), cnt.size());
	return b;
}

class TempFile {
public:
	explicit TempFile(const std::string &extension) {
		const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
		m_path = std::filesystem::temp_directory_path() /
		         ("kyty_pkg_test_" + std::to_string(stamp) + extension);
	}
	~TempFile() {
		std::error_code ec;
		std::filesystem::remove(m_path, ec);
	}
	void Write(const std::vector<uint8_t> &data) const {
		std::ofstream out(m_path, std::ios::binary | std::ios::trunc);
		out.write(reinterpret_cast<const char *>(data.data()),
		          static_cast<std::streamsize>(data.size()));
	}
	const std::filesystem::path &Path() const { return m_path; }

private:
	std::filesystem::path m_path;
};

TEST(PkgArchive, ReadsInnerFilesAndResolvesCaseInsensitively) {
	const std::string content = "case-insensitive pkg fixture\n";
	TempFile file(".pkg");
	file.Write(BuildPackage(content, R"({"titleId":"PKGT00001"})"));

	auto pkg = Common::PkgArchive::Open(file.Path());
	ASSERT_NE(pkg, nullptr);

	const auto exact = pkg->Find("Runtime/PackageDefinition.txt");
	ASSERT_TRUE(exact.has_value());
	EXPECT_TRUE(exact->is_file);
	EXPECT_EQ(exact->size, content.size());

	const auto folded = pkg->Find("runtime/packagedefinition.txt");
	ASSERT_TRUE(folded.has_value());
	EXPECT_EQ(folded->id, exact->id);

	std::string bytes(content.size(), '\0');
	EXPECT_EQ(pkg->Read(folded->id, 0, static_cast<uint32_t>(bytes.size()), bytes.data()),
	          content.size());
	EXPECT_EQ(bytes, content);

	const auto root = pkg->List("");
	ASSERT_EQ(root.size(), 2U);
	const auto runtime_it = std::find_if(root.begin(), root.end(), [](const auto &entry) {
		return entry.name == "Runtime";
	});
	ASSERT_NE(runtime_it, root.end());
	EXPECT_FALSE(runtime_it->is_file);

	const auto runtime = pkg->List("runtime");
	ASSERT_EQ(runtime.size(), 1U);
	EXPECT_EQ(runtime[0].name, "PackageDefinition.txt");
	EXPECT_TRUE(runtime[0].is_file);
}

TEST(PkgArchive, OverlaysCntEntriesUnderSceSys) {
	const std::string param = R"({"titleId":"PKGT00001"})";
	TempFile file(".pkg");
	file.Write(BuildPackage("inner\n", param));

	auto pkg = Common::PkgArchive::Open(file.Path());
	ASSERT_NE(pkg, nullptr);

	const auto entry = pkg->Find("sce_sys/param.json");
	ASSERT_TRUE(entry.has_value());
	EXPECT_TRUE(entry->is_file);
	EXPECT_EQ(entry->size, param.size());

	std::string bytes(param.size(), '\0');
	EXPECT_EQ(pkg->Read(entry->id, 0, static_cast<uint32_t>(bytes.size()), bytes.data()),
	          param.size());
	EXPECT_EQ(bytes, param);

	EXPECT_TRUE(pkg->Find("SCE_SYS/PARAM.JSON").has_value());
	const auto sce_sys = pkg->List("SCE_SYS");
	ASSERT_EQ(sce_sys.size(), 1U);
	EXPECT_EQ(sce_sys[0].name, "param.json");
	EXPECT_TRUE(sce_sys[0].is_file);
}

TEST(PkgArchive, RejectsNonPackageFile) {
	TempFile file(".pkg");
	file.Write({'n', 'o', 't', ' ', 'a', ' ', 'p', 'k', 'g'});
	EXPECT_EQ(Common::PkgArchive::Open(file.Path()), nullptr);
}

TEST(PkgArchive, OpensThroughArchiveVirtualPath) {
	const std::string content = "archive virtual path\n";
	TempFile file(".fpkg");
	file.Write(BuildPackage(content, R"({"titleId":"PKGT00001"})"));

	ASSERT_TRUE(Common::IsSupportedArchive(file.Path()));
	const auto archive = Common::MakeArchivePath(file.Path());
	auto       reader  = Common::OpenArchive(archive);
	ASSERT_NE(reader, nullptr);

	auto entry = Common::OpenArchiveFile(
	    Common::MakeArchivePath(file.Path(), "runtime/packagedefinition.txt"));
	ASSERT_NE(entry, nullptr);
	EXPECT_EQ(entry->Size(), content.size());
	std::string bytes(content.size(), '\0');
	uint32_t    read = 0;
	entry->Read(bytes.data(), static_cast<uint32_t>(bytes.size()), &read);
	EXPECT_EQ(read, content.size());
	EXPECT_EQ(bytes, content);
}

} // namespace

int main(int argc, char **argv) {
	::testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
