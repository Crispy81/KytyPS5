#include "common/pkgArchive.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <functional>
#include <future>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

extern "C" int kyty_kraken_decode_pfs_block(const uint8_t* payload, size_t payload_len,
                                            size_t uncompressed_len, int flags,
                                            size_t first_chunk_comp, uint8_t* out,
                                            size_t out_cap);

namespace Common {

namespace {

constexpr int64_t kPfsMagic       = 20130315;
constexpr uint64_t kOuterBlockSize = 0x10000;

bool DebugEnabled() {
	static const bool on = [] {
		const char* v = std::getenv("KYTY_PKG_DEBUG");
		return v != nullptr && v[0] == '1';
	}();
	return on;
}

struct PkgStats {
	std::atomic<uint64_t> read_calls {0};
	std::atomic<uint64_t> read_bytes {0};
	std::atomic<uint64_t> cache_hits {0};
	std::atomic<uint64_t> cache_misses {0};
	std::atomic<uint64_t> spans_decoded {0};
	std::atomic<uint64_t> decoded_bytes {0};
	std::atomic<uint64_t> decode_ns {0};
	std::atomic<uint64_t> wait_ns {0};
	std::atomic<uint64_t> outer_reads {0};
	std::atomic<uint64_t> outer_bytes {0};
	std::atomic<int64_t>  last_print_ms {0};
};

PkgStats& Stats() {
	static PkgStats* s = new PkgStats();
	return *s;
}

void PrintStats(const char* where) {
	const auto& s = Stats();
	const double decode_ms = static_cast<double>(s.decode_ns.load(std::memory_order_relaxed)) / 1.0e6;
	const double wait_ms   = static_cast<double>(s.wait_ns.load(std::memory_order_relaxed)) / 1.0e6;
	std::fprintf(stderr,
	             "[pkg-stats] %s read_calls=%llu read_bytes=%llu cache_hits=%llu "
	             "cache_misses=%llu spans_decoded=%llu decoded_bytes=%llu decode_ms=%.1f "
	             "wait_ms=%.1f outer_reads=%llu outer_bytes=%llu\n",
	             where,
	             static_cast<unsigned long long>(s.read_calls.load(std::memory_order_relaxed)),
	             static_cast<unsigned long long>(s.read_bytes.load(std::memory_order_relaxed)),
	             static_cast<unsigned long long>(s.cache_hits.load(std::memory_order_relaxed)),
	             static_cast<unsigned long long>(s.cache_misses.load(std::memory_order_relaxed)),
	             static_cast<unsigned long long>(s.spans_decoded.load(std::memory_order_relaxed)),
	             static_cast<unsigned long long>(s.decoded_bytes.load(std::memory_order_relaxed)),
	             decode_ms, wait_ms,
	             static_cast<unsigned long long>(s.outer_reads.load(std::memory_order_relaxed)),
	             static_cast<unsigned long long>(s.outer_bytes.load(std::memory_order_relaxed)));
	std::fflush(stderr);
}

bool StatsEnabled() {
	static const bool on = [] {
		const char* v = std::getenv("KYTY_PKG_STATS");
		const bool  e = v != nullptr && v[0] == '1';
		if (e) {
			std::atexit([] { PrintStats("exit"); });
		}
		return e;
	}();
	return on;
}

void StatsMaybePrint() {
	if (!StatsEnabled()) {
		return;
	}
	const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
	                        std::chrono::steady_clock::now().time_since_epoch())
	                        .count();
	auto&    s    = Stats();
	int64_t  last = s.last_print_ms.load(std::memory_order_relaxed);
	if (now_ms - last < 5000) {
		return;
	}
	if (s.last_print_ms.compare_exchange_strong(last, now_ms)) {
		PrintStats("periodic");
	}
}

size_t ParseCacheCapacity() {
	// KYTY_PKG_CACHE_MB: decoded span cache in MiB (default 256, 16..4096).
	long mb = 256;
	if (const char* v = std::getenv("KYTY_PKG_CACHE_MB"); v != nullptr && *v != '\0') {
		char* end = nullptr;
		errno     = 0;
		const long parsed = std::strtol(v, &end, 10);
		if (errno == 0 && end != v && *end == '\0' && parsed >= 16 && parsed <= 4096) {
			mb = parsed;
		} else if (DebugEnabled()) {
			std::fprintf(stderr, "[pkg] invalid KYTY_PKG_CACHE_MB='%s', using %ld\n", v, mb);
		}
	}
	return std::max<size_t>(1, static_cast<size_t>(mb) * 1024ULL * 1024ULL / 0x40000ULL);
}

template <typename T>
T LoadLe(const uint8_t* p) {
	T v {};
	std::memcpy(&v, p, sizeof(T));
	return v;
}

template <typename T>
T LoadBe(const uint8_t* p) {
	uint64_t v = 0;
	for (size_t i = 0; i < sizeof(T); i++) {
		v = (v << 8) | p[i];
	}
	return static_cast<T>(v);
}

struct FileIo {
#if defined(_WIN32)
	FILE*      f = nullptr;
	std::mutex m;
#else
	int fd = -1;
#endif

	~FileIo() {
#if defined(_WIN32)
		if (f != nullptr) {
			std::fclose(f);
		}
#else
		if (fd >= 0) {
			::close(fd);
		}
#endif
	}

	bool Open(const std::filesystem::path& path) {
#if defined(_WIN32)
		f = _wfopen(path.c_str(), L"rb");
		return f != nullptr;
#else
		fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
		return fd >= 0;
#endif
	}

	bool Size(int64_t* out) {
#if defined(_WIN32)
		std::lock_guard lock(m);
		if (_fseeki64(f, 0, SEEK_END) != 0) {
			return false;
		}
		*out = _ftelli64(f);
		return *out >= 0;
#else
		struct stat st {};
		if (::fstat(fd, &st) != 0) {
			return false;
		}
		*out = static_cast<int64_t>(st.st_size);
		return *out >= 0;
#endif
	}

	bool Read(uint64_t offset, void* dst, size_t size) {
#if defined(_WIN32)
		std::lock_guard lock(m);
		if (_fseeki64(f, static_cast<__int64>(offset), SEEK_SET) != 0) {
			return false;
		}
		auto* p = static_cast<uint8_t*>(dst);
		while (size > 0) {
			const size_t got = std::fread(p, 1, size, f);
			if (got == 0) {
				return false;
			}
			p += got;
			size -= got;
		}
		return true;
#else
		auto* p = static_cast<uint8_t*>(dst);
		while (size > 0) {
			ssize_t got;
			do {
				got = ::pread(fd, p, size, static_cast<off_t>(offset));
			} while (got < 0 && errno == EINTR);
			if (got <= 0) {
				return false;
			}
			p += got;
			offset += static_cast<uint64_t>(got);
			size -= static_cast<size_t>(got);
		}
		return true;
#endif
	}
};

std::string NormalizePath(std::string_view member) {
	std::string out;
	out.reserve(member.size());
	size_t i = 0;
	while (i < member.size() && (member[i] == '/' || member[i] == '\\')) {
		i++;
	}
	bool prev_slash = false;
	for (; i < member.size(); i++) {
		char c = member[i];
		if (c == '\\') {
			c = '/';
		}
		if (c == '/') {
			if (!prev_slash && !out.empty()) {
				out.push_back('/');
				prev_slash = true;
			}
			continue;
		}
		out.push_back(c);
		prev_slash = false;
	}
	while (!out.empty() && out.back() == '/') {
		out.pop_back();
	}
	return out;
}

struct PfsHeader {
	int64_t  version            = 0;
	int64_t  magic              = 0;
	uint16_t mode               = 0;
	uint32_t block_size         = 0;
	int64_t  dinode_count       = 0;
	int64_t  ndblock            = 0;
	int64_t  dinode_block_count = 0;
	int64_t  inode_block_start  = 0;
	uint8_t  seed[16] {};
};

struct Dinode {
	uint16_t mode        = 0;
	uint16_t nlink       = 0;
	uint32_t flags       = 0;
	int64_t  size        = 0;
	int64_t  size_comp   = 0;
	uint32_t blocks      = 0;
	int64_t  data_offset = 0;
	int64_t  db[12] {};
	int64_t  ib[5] {};
};

enum class DinodeKind { D32, S32, S64, Ppr };

size_t DinodeSize(DinodeKind kind) {
	switch (kind) {
		case DinodeKind::Ppr: return 0xA8;
		case DinodeKind::D32: return 0xA8;
		case DinodeKind::S32: return 0x2C8;
		case DinodeKind::S64: return 0x310;
	}
	return 0xA8;
}

DinodeKind KindFromMode(uint16_t mode) {
	if ((mode & 0x10) != 0) {
		return DinodeKind::Ppr;
	}
	if ((mode & 0x1) != 0) {
		return (mode & 0x2) != 0 ? DinodeKind::S64 : DinodeKind::S32;
	}
	return DinodeKind::D32;
}

bool ParsePfsHeader(const uint8_t* b, PfsHeader* h) {
	h->version            = LoadLe<int64_t>(b + 0x00);
	h->magic              = LoadLe<int64_t>(b + 0x08);
	h->mode               = LoadLe<uint16_t>(b + 0x1C);
	h->block_size         = LoadLe<uint32_t>(b + 0x20);
	h->dinode_count       = LoadLe<int64_t>(b + 0x30);
	h->ndblock            = LoadLe<int64_t>(b + 0x38);
	h->dinode_block_count = LoadLe<int64_t>(b + 0x40);
	h->inode_block_start  = LoadLe<int64_t>(b + 0xD8);
	std::memcpy(h->seed, b + 0x370, 16);
	return h->version == 2 && h->magic == kPfsMagic && h->block_size >= 0x1000 &&
	       h->block_size <= 0x100000 && h->dinode_count > 0 && h->dinode_count < 10000000;
}

Dinode ParseDinode(const uint8_t* e, DinodeKind kind) {
	Dinode d;
	d.mode      = LoadLe<uint16_t>(e + 0x00);
	d.nlink     = LoadLe<uint16_t>(e + 0x02);
	d.flags     = LoadLe<uint32_t>(e + 0x04);
	d.size      = LoadLe<int64_t>(e + 0x08);
	d.size_comp = LoadLe<int64_t>(e + 0x10);
	if (kind == DinodeKind::Ppr) {
		d.data_offset = LoadLe<int64_t>(e + 0x60);
		d.blocks      = d.size > 0 ? static_cast<uint32_t>((d.size + 0xFFFF) / 0x10000) : 1;
		return d;
	}
	d.blocks = LoadLe<uint32_t>(e + 0x60);
	if (kind == DinodeKind::D32) {
		for (int i = 0; i < 12; i++) {
			d.db[i] = LoadLe<int32_t>(e + 0x64 + i * 4);
		}
		for (int i = 0; i < 5; i++) {
			d.ib[i] = LoadLe<int32_t>(e + 0x94 + i * 4);
		}
	} else if (kind == DinodeKind::S32) {
		for (int i = 0; i < 12; i++) {
			d.db[i] = LoadLe<int32_t>(e + 0x64 + i * 36 + 32);
		}
		for (int i = 0; i < 5; i++) {
			d.ib[i] = LoadLe<int32_t>(e + 0x64 + 12 * 36 + i * 36 + 32);
		}
	} else {
		for (int i = 0; i < 12; i++) {
			d.db[i] = LoadLe<int64_t>(e + 0x68 + i * 40 + 32);
		}
		for (int i = 0; i < 5; i++) {
			d.ib[i] = LoadLe<int64_t>(e + 0x68 + 12 * 40 + i * 40 + 32);
		}
	}
	return d;
}

struct PfsFile {
	uint32_t              block_size  = 0x10000;
	bool                  contiguous  = true;
	uint32_t              start_block = 0;
	std::vector<uint32_t> blocks;
	uint64_t              stored_size = 0;
	bool                  compressed  = false;
	uint32_t              inode_flags = 0;
};

struct NapsFileOffset {
	uint64_t offset = 0;
	uint8_t  type   = 0;
};

struct NapsCblock {
	bool     is_run         = false;
	bool     is_terminal    = false;
	uint32_t coff_mod       = 0;
	uint32_t uoff_start     = 0;
	uint32_t clen_even_m1   = 0;
	uint8_t  even           = 0;
	uint8_t  odd            = 0;
	uint8_t  kde            = 0;
	uint8_t  shuffle        = 0;
	uint32_t coff_end_mod   = 0;
	uint32_t tweak_idx      = 0;
	uint8_t  key_table_idx  = 0;
	uint32_t coff_start_256k = 0;
};

struct NapsSpan {
	uint32_t index               = 0;
	uint64_t compressed_offset   = 0;
	uint32_t compressed_length   = 0;
	uint32_t first_chunk_comp    = 0;
	uint64_t uncompressed_offset = 0;
	uint32_t uncompressed_length = 0;
	uint8_t  even                = 0;
	uint8_t  odd                 = 0;
	uint8_t  kde                 = 0;
	uint8_t  shuffle             = 0;
};

struct NapsFile {
	uint64_t offset = 0;
	uint64_t length = 0;
	uint8_t  type   = 0;
};

int32_t Delta18(uint32_t next, uint32_t prev) {
	int32_t diff = static_cast<int32_t>(next) - static_cast<int32_t>(prev);
	if (diff <= 0) {
		diff += 262144;
	}
	return diff;
}

uint64_t AlignUp8(uint64_t v) {
	return (v + 7ULL) & ~7ULL;
}

std::string LowerAscii(std::string_view s) {
	std::string out(s);
	for (char& c : out) {
		if (c >= 'A' && c <= 'Z') {
			c = static_cast<char>(c - 'A' + 'a');
		}
	}
	return out;
}

struct NodeRef {
	bool     is_file = false;
	uint64_t size    = 0;
	uint64_t id      = 0;
};

struct StoredFile {
	enum class Kind { Inner, Cnt };
	Kind     kind        = Kind::Inner;
	uint64_t size        = 0;
	uint64_t offset      = 0;
	uint32_t inode_flags = 0;
	bool     compressed  = false;
};


} // namespace

struct PkgArchive::Impl {
	FileIo io;

	uint64_t   outer_pfs_off = 0;
	PfsHeader  outer_hdr;
	PfsFile    pfs_image_file;
	PfsFile    naps_file;

	std::vector<NapsFileOffset> fidx;
	std::vector<std::array<uint8_t, 10>> u2c;
	std::vector<NapsCblock> cbi;
	std::vector<NapsSpan> spans;
	std::vector<NapsFile> ident_files;
	uint64_t total_uncompressed = 0;

	uint64_t cnt_offset      = 0;
	uint64_t inner_sb_offset = 0;
	uint32_t inner_block_size = 0x10000;
	DinodeKind inner_kind     = DinodeKind::Ppr;
	std::vector<Dinode> inner_dinodes;

	std::unordered_map<std::string, NodeRef> nodes;
	std::unordered_map<std::string, std::string> lower_paths;
	std::vector<StoredFile> files;

	struct CacheEntry {
		uint32_t                                       index = 0;
		std::shared_ptr<const std::vector<uint8_t>>    data;
	};
	struct Inflight {
		std::promise<std::shared_ptr<const std::vector<uint8_t>>> promise;
		std::shared_future<std::shared_ptr<const std::vector<uint8_t>>> future;
		Inflight(): future(promise.get_future().share()) {}
	};
	std::mutex                                                     cache_mutex;
	std::list<CacheEntry>                                          cache_lru;
	std::unordered_map<uint32_t, std::list<CacheEntry>::iterator> cache_map;
	std::unordered_map<uint32_t, std::shared_ptr<Inflight>>        inflight;
	size_t                                                         cache_capacity = ParseCacheCapacity();

	bool ReadAt(uint64_t offset, void* dst, size_t size) {
		if (StatsEnabled()) {
			Stats().outer_reads.fetch_add(1, std::memory_order_relaxed);
			Stats().outer_bytes.fetch_add(size, std::memory_order_relaxed);
		}
		return io.Read(offset, dst, size);
	}

	// ---- outer PFS ----

	bool ReadOuterFile(const PfsFile& f, uint64_t offset, void* dst, size_t size) {
		if (offset > f.stored_size || size > f.stored_size - offset) {
			return false;
		}
		auto* out = static_cast<uint8_t*>(dst);
		if (f.contiguous) {
			return ReadAt(outer_pfs_off +
			                  static_cast<uint64_t>(f.start_block) * f.block_size + offset,
			              out, size);
		}
		while (size > 0) {
			const uint64_t block_idx = offset / f.block_size;
			const uint64_t in_block  = offset % f.block_size;
			if (block_idx >= f.blocks.size()) {
				return false;
			}
			const auto chunk = static_cast<size_t>(
			    std::min<uint64_t>(size, f.block_size - in_block));
			if (!ReadAt(outer_pfs_off +
			                static_cast<uint64_t>(f.blocks[block_idx]) * f.block_size + in_block,
			            out, chunk)) {
				return false;
			}
			out += chunk;
			offset += chunk;
			size -= chunk;
		}
		return true;
	}

	bool ResolveOuterBlocks(const Dinode& d, bool is_signed, std::vector<uint32_t>* out) {
		out->clear();
		out->reserve(static_cast<size_t>(d.blocks));
		const uint32_t direct = std::min<uint32_t>(d.blocks, is_signed ? 12 : 12);
		for (uint32_t i = 0; i < direct; i++) {
			if (d.db[i] < 0) {
				return false;
			}
			out->push_back(static_cast<uint32_t>(d.db[i]));
		}
		uint64_t remaining = d.blocks > direct ? d.blocks - direct : 0;
		auto read_map = [&](uint64_t map_block, std::vector<uint32_t>* vals) -> bool {
			std::vector<uint8_t> buf(outer_hdr.block_size);
			if (!ReadAt(outer_pfs_off + map_block * outer_hdr.block_size, buf.data(),
			            buf.size())) {
				return false;
			}
			vals->clear();
			const uint32_t n = outer_hdr.block_size / 36;
			vals->reserve(n);
			for (uint32_t i = 0; i < n; i++) {
				vals->push_back(LoadLe<uint32_t>(buf.data() + i * 36 + 32));
			}
			return true;
		};
		std::function<bool(uint64_t, int)> rec = [&](uint64_t map_block, int depth) -> bool {
			if (map_block == 0 || remaining == 0) {
				return true;
			}
			std::vector<uint32_t> vals;
			if (!read_map(map_block, &vals)) {
				return false;
			}
			for (uint32_t v : vals) {
				if (remaining == 0) {
					break;
				}
				if (depth == 1) {
					out->push_back(v);
					remaining--;
				} else if (!rec(v, depth - 1)) {
					return false;
				}
			}
			return true;
		};
		if (is_signed) {
			for (int j = 0; j < 5 && remaining > 0; j++) {
				if (d.ib[j] <= 0) {
					continue;
				}
				if (!rec(static_cast<uint64_t>(d.ib[j]), j + 1)) {
					return false;
				}
			}
		}
		return remaining == 0;
	}

	bool MakeOuterFile(const Dinode& d, bool is_signed, PfsFile* out) {
		out->block_size  = outer_hdr.block_size;
		out->stored_size = static_cast<uint64_t>(d.size);
		out->inode_flags = d.flags;
		out->compressed  = (d.flags & 0x1) != 0;
		out->blocks.clear();
		if (is_signed && d.blocks > 1) {
			if (!ResolveOuterBlocks(d, is_signed, &out->blocks)) {
				if (DebugEnabled()) std::fprintf(stderr, "[pkg] ResolveOuterBlocks failed blocks=%u db0=%lld ib0=%lld ib1=%lld\n", d.blocks, (long long)d.db[0], (long long)d.ib[0], (long long)d.ib[1]);
				return false;
			}
			bool contig = true;
			for (size_t i = 1; i < out->blocks.size(); i++) {
				if (out->blocks[i] != out->blocks[i - 1] + 1) {
					contig = false;
					break;
				}
			}
			out->contiguous  = contig;
			out->start_block = contig && !out->blocks.empty() ? out->blocks.front() : 0;
		} else {
			if (d.db[0] < 0) {
				return false;
			}
			out->contiguous  = true;
			out->start_block = static_cast<uint32_t>(d.db[0]);
		}
		return true;
	}

	bool ParseOuter(uint64_t pfs_off, uint64_t pfs_size) {
		outer_pfs_off = pfs_off;
		const DinodeKind outer_kind = KindFromMode(outer_hdr.mode);
		const bool       is_signed  = (outer_hdr.mode & 0x1) != 0;
		const size_t     dsize      = DinodeSize(outer_kind);
		if (outer_hdr.block_size == 0 || outer_hdr.dinode_block_count <= 0 ||
		    outer_hdr.dinode_block_count > 1024) {
			if (DebugEnabled()) std::fprintf(stderr, "[pkg] ParseOuter: bad header bs=0x%x dbc=%lld\n", outer_hdr.block_size, (long long)outer_hdr.dinode_block_count);
			return false;
		}
		const uint64_t inode_table = static_cast<uint64_t>(outer_hdr.inode_block_start) *
		                             outer_hdr.block_size;
		const uint64_t inode_bytes = static_cast<uint64_t>(outer_hdr.dinode_block_count) *
		                             outer_hdr.block_size;
		if (inode_table + inode_bytes > pfs_size || inode_bytes > (256ULL << 20)) {
			if (DebugEnabled()) std::fprintf(stderr, "[pkg] ParseOuter: inode table out of range table=0x%llx bytes=0x%llx pfs=0x%llx\n", (unsigned long long)inode_table, (unsigned long long)inode_bytes, (unsigned long long)pfs_size);
			return false;
		}
		std::vector<uint8_t> inode_buf(static_cast<size_t>(inode_bytes));
		if (!ReadAt(pfs_off + inode_table, inode_buf.data(), inode_buf.size())) {
			if (DebugEnabled()) std::fprintf(stderr, "[pkg] ParseOuter: read inode table failed\n");
			return false;
		}
		const size_t per_block = outer_hdr.block_size / dsize;
		std::vector<Dinode> dinodes(static_cast<size_t>(outer_hdr.dinode_count));
		size_t count = 0;
		for (int64_t b = 0; b < outer_hdr.dinode_block_count && count < dinodes.size(); b++) {
			const uint8_t* base =
			    inode_buf.data() + static_cast<size_t>(b) * outer_hdr.block_size;
			for (size_t j = 0; j < per_block && count < dinodes.size(); j++) {
				dinodes[count++] = ParseDinode(base + j * dsize, outer_kind);
			}
		}
		bool found_pfs  = false;
		bool found_naps = false;
		std::unordered_set<uint32_t> visited;
		std::function<bool(uint32_t, int)> walk = [&](uint32_t inode_idx, int depth) -> bool {
			std::vector<uint8_t> block_buf;
			if (inode_idx >= dinodes.size() || depth > 64 || !visited.insert(inode_idx).second) {
				return false;
			}
			const Dinode& d = dinodes[inode_idx];
			if ((d.mode & 0x4000) == 0) {
				return true;
			}
			uint32_t nblocks;
			if (outer_kind == DinodeKind::Ppr) {
				nblocks = d.size > 0 ? static_cast<uint32_t>(
				                           (d.size + outer_hdr.block_size - 1) /
				                           outer_hdr.block_size)
				                     : 1;
				if (nblocks > 1) {
					nblocks = 1;
				}
			} else {
				nblocks = d.blocks > 0 ? d.blocks : 1;
			}
			for (uint32_t bi = 0; bi < nblocks; bi++) {
				uint64_t block_no;
				if (outer_kind == DinodeKind::Ppr) {
					block_no =
					    static_cast<uint64_t>(d.data_offset) / outer_hdr.block_size + bi;
				} else {
					block_no = static_cast<uint64_t>(d.db[0]) + bi;
				}
				block_buf.resize(outer_hdr.block_size);
				if (!ReadAt(pfs_off + block_no * outer_hdr.block_size, block_buf.data(), block_buf.size())) {
					if (DebugEnabled()) std::fprintf(stderr, "[pkg] ParseOuter: read dir block %llu failed (inode %u)\n", (unsigned long long)block_no, inode_idx);
					return false;
				}
				size_t pos = 0;
				while (pos + 16 <= block_buf.size()) {
					const uint32_t ino  = LoadLe<uint32_t>(block_buf.data() + pos);
					const int32_t  type = LoadLe<int32_t>(block_buf.data() + pos + 4);
					const int32_t  nlen = LoadLe<int32_t>(block_buf.data() + pos + 8);
					const int32_t  esz  = LoadLe<int32_t>(block_buf.data() + pos + 12);
					if (esz == 0) {
						break;
					}
					if (esz < 16 || nlen < 0 || nlen > esz - 16 ||
					    pos + static_cast<size_t>(esz) > block_buf.size()) {
						if (DebugEnabled()) std::fprintf(stderr, "[pkg] ParseOuter: bad dirent pos=%zu type=%d nlen=%d esz=%d ino=%u\n", pos, type, nlen, esz, ino);
						return false;
					}
					std::string name(reinterpret_cast<const char*>(block_buf.data() + pos + 16),
					                 static_cast<size_t>(nlen));
					const auto nul = name.find('\0');
					if (nul != std::string::npos) {
						name.resize(nul);
					}
					pos += static_cast<size_t>(esz);
					if (name.empty() || name == "." || name == ".." || ino >= dinodes.size()) {
						continue;
					}
					if (type == 3) {
						if (!walk(ino, depth + 1)) {
							return false;
						}
					} else if (type == 2) {
						if (name == "pfs_image.dat") {
							if (!MakeOuterFile(dinodes[ino], is_signed, &pfs_image_file)) {
								return false;
							}
							found_pfs = true;
						} else if (name == "naps_pkg_layout.dat") {
							if (!MakeOuterFile(dinodes[ino], is_signed, &naps_file)) {
								return false;
							}
							found_naps = true;
						}
					}
				}
			}
			return true;
		};
		if (!walk(0, 0)) {
			if (DebugEnabled()) std::fprintf(stderr, "[pkg] ParseOuter: walk failed\n");
			return false;
		}
		if (DebugEnabled()) {
			std::fprintf(stderr,
			             "[pkg] outer mode=0x%x pfs=%d naps=%d pfs_size=0x%llx naps_size=0x%llx "
			             "contig_pfs=%d\n",
			             outer_hdr.mode, found_pfs, found_naps,
			             static_cast<unsigned long long>(pfs_image_file.stored_size),
			             static_cast<unsigned long long>(naps_file.stored_size),
			             pfs_image_file.contiguous ? 1 : 0);
		}
		return found_pfs && found_naps;
	}

	// ---- NAPS ----

	uint32_t ResolveU2c(uint32_t ublock) const {
		const auto& e    = u2c[ublock >> 3];
		uint32_t    base = static_cast<uint32_t>(e[0]) | (static_cast<uint32_t>(e[1]) << 8) |
		                   (static_cast<uint32_t>(e[2]) << 16);
		if ((ublock & 7) == 0) {
			return base;
		}
		return base + e[3 + (ublock & 7) - 1];
	}

	int64_t ResolveCblockIndex(uint64_t uncompressed_offset) const {
		const uint32_t ublock = static_cast<uint32_t>(uncompressed_offset >> 18);
		if (ublock >= static_cast<uint32_t>(u2c.size()) * 8U) {
			return -1;
		}
		const uint32_t lo = ResolveU2c(ublock);
		uint32_t       hi;
		if (ublock + 1 < static_cast<uint32_t>(u2c.size()) * 8U) {
			hi = ResolveU2c(ublock + 1);
		} else {
			hi = static_cast<uint32_t>(cbi.size());
		}
		if (lo >= cbi.size()) {
			return -1;
		}
		if (hi > cbi.size()) {
			hi = static_cast<uint32_t>(cbi.size());
		}
		const uint64_t base = static_cast<uint64_t>(ublock) << 18;
		for (uint32_t i = lo; i < hi; i++) {
			const auto& c = cbi[i];
			if (!c.is_run && !c.is_terminal && uncompressed_offset == base + c.uoff_start) {
				return static_cast<int64_t>(i);
			}
		}
		return -1;
	}

	bool BuildSpans() {
		spans.clear();
		ident_files.clear();
		if (fidx.size() < 2) {
			return false;
		}
		const uint32_t num_files = static_cast<uint32_t>(fidx.size());
		total_uncompressed       = fidx.back().offset;
		for (uint32_t i = 0; i + 1 < num_files; i++) {
			const uint64_t start = fidx[i].offset;
			const uint64_t end   = fidx[i + 1].offset;
			if (end < start) {
				return false;
			}
			ident_files.push_back({start, end - start, fidx[i].type});
		}
		uint32_t expected_spans = 0;
		for (const auto& c : cbi) {
			if (!c.is_run && !c.is_terminal) {
				expected_spans++;
			}
		}
		NapsSpan* prev = nullptr;
		for (const auto& f : ident_files) {
			if ((f.type & 0x40) != 0) {
				if (spans.empty()) {
					return false;
				}
				continue;
			}
			uint64_t pos = f.offset;
			uint64_t rem = f.length;
			int64_t  idx = ResolveCblockIndex(pos);
			if (idx < 0) {
				if (DebugEnabled()) {
					std::fprintf(stderr, "[pkg] NAPS: no CblockInfo at 0x%llx\n",
					             static_cast<unsigned long long>(pos));
				}
				return false;
			}
			while (rem > 0) {
				if (idx >= static_cast<int64_t>(cbi.size())) {
					return false;
				}
				const auto& c = cbi[static_cast<size_t>(idx)];
				if (c.is_run) {
					idx++;
					continue;
				}
				if (c.is_terminal) {
					return false;
				}
				const int64_t idx2 = idx + 1;
				if (idx2 >= static_cast<int64_t>(cbi.size())) {
					return false;
				}
				const auto& next = cbi[static_cast<size_t>(idx2)];
				const int64_t idx5 = next.is_run ? idx2 + 1 : idx2;
				if (idx5 >= static_cast<int64_t>(cbi.size())) {
					return false;
				}
				const auto& after = cbi[static_cast<size_t>(idx5)];
				if (after.is_run) {
					return false;
				}
				const uint32_t next_coff = next.is_run ? next.coff_end_mod : next.coff_mod;
				const int32_t  comp_len  = Delta18(next_coff, c.coff_mod);
				const int32_t  uncomp_len = Delta18(after.uoff_start, c.uoff_start);
				if (comp_len <= 0 || uncomp_len <= 0 || uncomp_len > 262144) {
					return false;
				}
				if (static_cast<uint64_t>(uncomp_len) > rem) {
					return false;
				}
				uint64_t stored_off = 0;
				if (idx > 0 && cbi[static_cast<size_t>(idx - 1)].is_run) {
					const auto& run = cbi[static_cast<size_t>(idx - 1)];
					stored_off = (static_cast<uint64_t>(run.coff_start_256k) << 18) | c.coff_mod;
				} else {
					if (prev == nullptr) {
						return false;
					}
					stored_off = prev->compressed_offset + prev->compressed_length;
				}
				NapsSpan s;
				s.index               = static_cast<uint32_t>(spans.size());
				s.compressed_offset   = stored_off;
				s.compressed_length   = static_cast<uint32_t>(comp_len);
				s.first_chunk_comp    = c.clen_even_m1 + 1;
				s.uncompressed_offset = pos;
				s.uncompressed_length = static_cast<uint32_t>(uncomp_len);
				s.even                = c.even;
				s.odd                 = c.odd;
				s.kde                 = c.kde;
				s.shuffle             = c.shuffle;
				spans.push_back(s);
				prev = &spans.back();
				pos += static_cast<uint64_t>(uncomp_len);
				rem -= static_cast<uint64_t>(uncomp_len);
				idx++;
			}
		}
		if (spans.size() != expected_spans) {
			if (DebugEnabled()) {
				std::fprintf(stderr, "[pkg] NAPS: built %zu spans, expected %u\n", spans.size(),
				             expected_spans);
			}
			return false;
		}
		if (DebugEnabled()) {
			std::fprintf(stderr, "[pkg] NAPS: %zu spans, %zu files, logical 0x%llx\n",
			             spans.size(), ident_files.size(),
			             static_cast<unsigned long long>(total_uncompressed));
		}
		return true;
	}

	bool ParseNaps(const std::vector<uint8_t>& blob) {
		if (blob.size() < 16) {
			return false;
		}
		const uint64_t w0 = LoadLe<uint64_t>(blob.data());
		const uint64_t w1 = LoadLe<uint64_t>(blob.data() + 8);
		const uint32_t num_files   = static_cast<uint32_t>(w0 & 0xFFFFFF) + 1;
		const uint8_t  comp_type   = static_cast<uint8_t>((w0 >> 24) & 0x3);
		const uint32_t num_shuffle = static_cast<uint32_t>((w0 >> 28) & 0xF);
		const uint32_t num_ublocks = static_cast<uint32_t>((w0 >> 32) & 0x7FFFFF);
		const uint32_t num_outer   = static_cast<uint32_t>(w1 & 0xFFFFFF);
		const uint32_t num_cbi     = static_cast<uint32_t>((w1 >> 24) & 0xFFFFFF) + 2;
		if (DebugEnabled()) {
			std::fprintf(stderr,
			             "[pkg] NAPS files=%u comp=%u shuffle=%u ublocks=%u outer=%u cbi=%u\n",
			             num_files, comp_type, num_shuffle, num_ublocks, num_outer, num_cbi);
		}
		const uint64_t fidx_start = 16ULL + static_cast<uint64_t>(num_outer) * 8ULL +
		                            static_cast<uint64_t>(num_shuffle) * 8ULL;
		const uint64_t fidx_bytes = static_cast<uint64_t>(num_files) * 6ULL;
		const uint64_t u2c_count  = (static_cast<uint64_t>(num_ublocks) + 8ULL) >> 3;
		const uint64_t upos       = fidx_start + fidx_bytes;
		const uint64_t cpos       = AlignUp8(upos + u2c_count * 10ULL);
		const uint64_t total      = AlignUp8(cpos + static_cast<uint64_t>(num_cbi) * 9ULL);
		if (total > blob.size() || fidx_start + fidx_bytes > blob.size() ||
		    upos + u2c_count * 10ULL > blob.size() || num_files < 2 || num_cbi > 4000000) {
			return false;
		}
		fidx.resize(num_files);
		for (uint32_t i = 0; i < num_files; i++) {
			const uint8_t* e = blob.data() + fidx_start + static_cast<uint64_t>(i) * 6;
			uint64_t       off = 0;
			for (int k = 0; k < 5; k++) {
				off |= static_cast<uint64_t>(e[k]) << (8 * k);
			}
			fidx[i] = {off, e[5]};
		}
		u2c.resize(static_cast<size_t>(u2c_count));
		for (uint64_t i = 0; i < u2c_count; i++) {
			std::memcpy(u2c[static_cast<size_t>(i)].data(), blob.data() + upos + i * 10, 10);
		}
		cbi.resize(num_cbi);
		for (uint32_t i = 0; i < num_cbi; i++) {
			const uint8_t* raw = blob.data() + cpos + static_cast<uint64_t>(i) * 9;
			const uint64_t lo = LoadLe<uint64_t>(raw);
			const uint64_t hi = raw[8]; // bits 64..71
			auto& c = cbi[i];
			c.is_run = ((lo >> 18) & 1) != 0;
			if (!c.is_run) {
				c.coff_mod     = static_cast<uint32_t>(lo & 0x3FFFF);
				c.is_terminal  = ((lo >> 19) & 1) != 0;
				c.uoff_start   = static_cast<uint32_t>((lo >> 20) & 0x3FFFF);
				c.clen_even_m1 = static_cast<uint32_t>((lo >> 38) & 0x1FFFF);
				c.even         = static_cast<uint8_t>((lo >> 55) & 7);
				c.odd          = static_cast<uint8_t>((lo >> 58) & 7);
				c.kde = static_cast<uint8_t>(((lo >> 61) & 7) | ((hi & 7) << 3));
				c.shuffle = static_cast<uint8_t>((hi >> 4) & 15);
			} else {
				c.coff_end_mod  = static_cast<uint32_t>(lo & 0x3FFFF);
				c.tweak_idx     = static_cast<uint32_t>((lo >> 20) & 0x0FFFFFFF);
				c.key_table_idx = static_cast<uint8_t>((lo >> 48) & 3);
				c.coff_start_256k =
				    static_cast<uint32_t>(((lo >> 50) & 0x3FFF) | ((hi & 0xFF) << 14));
			}
		}
		return BuildSpans();
	}

	bool DecodeSpan(const NapsSpan& span, const uint8_t* stored, std::vector<uint8_t>* out) {
		if (span.kde != 0 || span.shuffle != 0) {
			if (DebugEnabled()) {
				std::fprintf(stderr, "[pkg] span %u unsupported kde=%u shuffle=%u\n", span.index,
				             span.kde, span.shuffle);
			}
			return false;
		}
		out->assign(span.uncompressed_length, 0);
		if (span.compressed_length == span.uncompressed_length) {
			std::memcpy(out->data(), stored, span.uncompressed_length);
			return true;
		}
		const bool zero_candidate =
		    ((span.odd == 1 && span.compressed_length == 16 && span.uncompressed_length > 16) ||
		     (span.odd == 0 && span.compressed_length == 8 && span.uncompressed_length > 8 &&
		      span.uncompressed_length <= 131072)) &&
		    span.first_chunk_comp == 8 && span.even == 1 && span.kde == 0 && span.shuffle == 0;
		if (zero_candidate) {
			bool ok = true;
			for (uint32_t i = 0; i + 8 <= span.compressed_length; i += 8) {
				if (stored[i + 6] != 0x40 || stored[i + 7] != 0) {
					ok = false;
					break;
				}
			}
			if (ok) {
				return true;
			}
		}
		const int flags = ((span.even & 4) != 0 ? 0x02 : 0) |
		                  ((span.even & 2) != 0 ? 0x01 : 0) |
		                  ((span.odd & 4) != 0 ? 0x20 : 0) |
		                  ((span.odd & 2) != 0 ? 0x10 : 0);
		const size_t first_chunk =
		    span.uncompressed_length > 131072 ? span.first_chunk_comp : 0;
		const int rc = kyty_kraken_decode_pfs_block(stored, span.compressed_length,
		                                            span.uncompressed_length, flags, first_chunk,
		                                            out->data(), out->size());
		if (rc != 0) {
			if (DebugEnabled()) {
				std::fprintf(stderr,
				             "[pkg] Kraken span %u failed rc=%d comp=%u uncomp=%u first=%u even=%u odd=%u\n",
				             span.index, rc, span.compressed_length, span.uncompressed_length,
				             span.first_chunk_comp, span.even, span.odd);
			}
			return false;
		}
		return true;
	}

	std::shared_ptr<const std::vector<uint8_t>> GetSpan(const NapsSpan& span) {
		const bool stats = StatsEnabled();
		std::shared_ptr<Inflight> inf;
		bool leader = false;
		{
			std::lock_guard lock(cache_mutex);
			auto it = cache_map.find(span.index);
			if (it != cache_map.end()) {
				cache_lru.splice(cache_lru.begin(), cache_lru, it->second);
				auto data = cache_lru.front().data;
				if (stats) {
					Stats().cache_hits.fetch_add(1, std::memory_order_relaxed);
				}
				return data;
			}
			if (stats) {
				Stats().cache_misses.fetch_add(1, std::memory_order_relaxed);
			}
			auto iit = inflight.find(span.index);
			if (iit != inflight.end()) {
				inf = iit->second;
			} else {
				inf = std::make_shared<Inflight>();
				inflight.emplace(span.index, inf);
				leader = true;
			}
		}

		if (!leader) {
			const auto t0 = std::chrono::steady_clock::now();
			auto       data = inf->future.get();
			if (stats) {
				const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
				                    std::chrono::steady_clock::now() - t0)
				                    .count();
				Stats().wait_ns.fetch_add(static_cast<uint64_t>(ns), std::memory_order_relaxed);
			}
			return data;
		}

		auto data = std::make_shared<std::vector<uint8_t>>();
		bool ok   = false;
		{
			const auto t0 = std::chrono::steady_clock::now();
			std::vector<uint8_t> stored(span.compressed_length);
			if (ReadOuterFile(pfs_image_file, span.compressed_offset, stored.data(),
			                  stored.size())) {
				ok = DecodeSpan(span, stored.data(), data.get());
			}
			if (stats) {
				const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
				                    std::chrono::steady_clock::now() - t0)
				                    .count();
				Stats().decode_ns.fetch_add(static_cast<uint64_t>(ns), std::memory_order_relaxed);
				Stats().spans_decoded.fetch_add(1, std::memory_order_relaxed);
				if (ok) {
					Stats().decoded_bytes.fetch_add(data->size(), std::memory_order_relaxed);
				}
			}
		}

		std::shared_ptr<const std::vector<uint8_t>> result;
		if (ok) {
			result = data;
			std::lock_guard lock(cache_mutex);
			if (!cache_map.contains(span.index)) {
				cache_lru.push_front(CacheEntry {span.index, result});
				cache_map[span.index] = cache_lru.begin();
				while (cache_lru.size() > cache_capacity) {
					cache_map.erase(cache_lru.back().index);
					cache_lru.pop_back();
				}
			}
		}
		inf->promise.set_value(result);
		{
			std::lock_guard lock(cache_mutex);
			inflight.erase(span.index);
		}
		return result;
	}

	bool ReadInner(uint64_t offset, uint32_t size, void* dst) {
		if (size == 0) {
			return true;
		}
		if (offset > total_uncompressed || size > total_uncompressed - offset) {
			return false;
		}
		auto* out = static_cast<uint8_t*>(dst);
		while (size > 0) {
			size_t lo = 0, hi = spans.size();
			while (lo < hi) {
				const size_t mid = (lo + hi) / 2;
				const auto&  s   = spans[mid];
				if (s.uncompressed_offset + s.uncompressed_length > offset) {
					hi = mid;
				} else {
					lo = mid + 1;
				}
			}
			if (lo >= spans.size()) {
				return false;
			}
			const auto& span = spans[lo];
			if (offset < span.uncompressed_offset) {
				return false;
			}
			auto data = GetSpan(span);
			if (!data) {
				return false;
			}
			const uint32_t in_span = static_cast<uint32_t>(offset - span.uncompressed_offset);
			const uint32_t take = std::min<uint32_t>(size, span.uncompressed_length - in_span);
			std::memcpy(out, data->data() + in_span, take);
			out += take;
			offset += take;
			size -= take;
		}
		return true;
	}

	// ---- inner PFS tree ----

	void AddNode(const std::string& path, bool is_file, uint64_t size, uint64_t id) {
		if (path.empty()) {
			return;
		}
		size_t pos = 0;
		while (true) {
			pos = path.find('/', pos);
			if (pos == std::string::npos) {
				break;
			}
			const std::string parent = path.substr(0, pos);
			if (!nodes.contains(parent)) {
				nodes[parent] = NodeRef {false, 0, 0};
				lower_paths[LowerAscii(parent)] = parent;
			}
			pos++;
		}
		nodes[path] = NodeRef {is_file, size, id};
		lower_paths[LowerAscii(path)] = path;
	}

	bool ReadInnerDirBlock(uint32_t inode_idx, uint32_t block_index, std::vector<uint8_t>* out) {
		if (inode_idx >= inner_dinodes.size()) {
			return false;
		}
		const Dinode& d = inner_dinodes[inode_idx];
		uint64_t      off;
		if (inner_kind == DinodeKind::Ppr) {
			off = static_cast<uint64_t>(d.data_offset) +
			      static_cast<uint64_t>(block_index) * inner_block_size;
		} else {
			if (block_index == 0) {
				off = static_cast<uint64_t>(d.db[0]) * inner_block_size;
			} else {
				// Only direct blocks are needed for directory listings in practice.
				if (block_index >= 12 || d.db[block_index] < 0) {
					return false;
				}
				off = static_cast<uint64_t>(d.db[block_index]) * inner_block_size;
			}
		}
		out->resize(inner_block_size);
		return ReadInner(off, inner_block_size, out->data());
	}

	struct Child {
		uint32_t    ino  = 0;
		int32_t     type = 0;
		std::string name;
	};

	bool ListInnerDir(uint32_t inode_idx, std::vector<Child>* children) {
		if (inode_idx >= inner_dinodes.size()) {
			return false;
		}
		const Dinode& d = inner_dinodes[inode_idx];
		if ((d.mode & 0x4000) == 0) {
			return false;
		}
		uint32_t nblocks;
		if (inner_kind == DinodeKind::Ppr) {
			nblocks = d.size > 0 ? static_cast<uint32_t>((d.size + inner_block_size - 1) /
			                                             inner_block_size)
			                     : 1;
			if (nblocks > 64) {
				nblocks = 64;
			}
		} else {
			nblocks = d.blocks > 0 ? d.blocks : 1;
		}
		std::vector<uint8_t> buf;
		for (uint32_t bi = 0; bi < nblocks; bi++) {
			if (!ReadInnerDirBlock(inode_idx, bi, &buf)) {
				return false;
			}
			size_t pos = 0;
			while (pos + 16 <= buf.size()) {
				const uint32_t ino  = LoadLe<uint32_t>(buf.data() + pos);
				const int32_t  type = LoadLe<int32_t>(buf.data() + pos + 4);
				const int32_t  nlen = LoadLe<int32_t>(buf.data() + pos + 8);
				const int32_t  esz  = LoadLe<int32_t>(buf.data() + pos + 12);
				if (esz == 0) {
					break;
				}
				if (esz < 16 || nlen < 0 || nlen > esz - 16 ||
				    pos + static_cast<size_t>(esz) > buf.size()) {
					return false;
				}
				std::string name(reinterpret_cast<const char*>(buf.data() + pos + 16),
				                 static_cast<size_t>(nlen));
				const auto nul = name.find('\0');
				if (nul != std::string::npos) {
					name.resize(nul);
				}
				pos += static_cast<size_t>(esz);
				if (name.empty() || name == "." || name == "..") {
					continue;
				}
				children->push_back({ino, type, std::move(name)});
			}
		}
		return true;
	}

	bool WalkInnerDir(uint32_t inode_idx, const std::string& path, int depth,
	                  std::unordered_set<uint32_t>* seen) {
		if (depth > 64 || inode_idx >= inner_dinodes.size() || !seen->insert(inode_idx).second) {
			return false;
		}
		std::vector<Child> children;
		if (!ListInnerDir(inode_idx, &children)) {
			return false;
		}
		for (auto& ch : children) {
			if (ch.ino >= inner_dinodes.size()) {
				continue;
			}
			const std::string child_path = path.empty() ? ch.name : path + "/" + ch.name;
			if (ch.type == 3) {
				AddNode(child_path, false, 0, 0);
				if (!WalkInnerDir(ch.ino, child_path, depth + 1, seen)) {
					return false;
				}
			} else if (ch.type == 2) {
				const Dinode& d = inner_dinodes[ch.ino];
				if (d.size < 0) {
					continue;
				}
				StoredFile sf;
				sf.kind        = StoredFile::Kind::Inner;
				sf.size        = static_cast<uint64_t>(d.size);
				sf.inode_flags = d.flags;
				sf.compressed  = (d.flags & 0x1) != 0;
				if (inner_kind == DinodeKind::Ppr) {
					sf.offset = static_cast<uint64_t>(d.data_offset);
				} else {
					sf.offset = static_cast<uint64_t>(d.db[0]) * inner_block_size;
				}
				const uint64_t id = files.size() + 1;
				files.push_back(sf);
				AddNode(child_path, true, sf.size, id);
			}
		}
		return true;
	}

	bool ParseInner() {
		// Locate the inner superblock: last file boundaries (metadata is usually the last file).
		auto is_sb = [&](uint64_t off) -> bool {
			if (off % kOuterBlockSize != 0 || off + 16 > total_uncompressed) {
				return false;
			}
			uint8_t probe[16] {};
			if (!ReadInner(off, 16, probe)) {
				return false;
			}
			return LoadLe<uint64_t>(probe) == 2 && LoadLe<uint64_t>(probe + 8) == kPfsMagic;
		};
		bool found = false;
		for (auto it = ident_files.rbegin(); it != ident_files.rend() && !found; ++it) {
			if ((it->type & 0x40) == 0 && is_sb(it->offset)) {
				inner_sb_offset = it->offset;
				found           = true;
			}
		}
		if (!found && is_sb(0)) {
			inner_sb_offset = 0;
			found           = true;
		}
		if (!found) {
			const uint64_t last = (total_uncompressed / kOuterBlockSize - 1) * kOuterBlockSize;
			const uint64_t lim  = last > 256ULL * 1024 * 1024 ? last - 256ULL * 1024 * 1024 : 0;
			for (uint64_t off = last; off >= lim && !found; off -= kOuterBlockSize) {
				if (is_sb(off)) {
					inner_sb_offset = off;
					found           = true;
				}
				if (off < kOuterBlockSize) {
					break;
				}
			}
		}
		if (!found) {
			if (DebugEnabled()) {
				std::fprintf(stderr, "[pkg] inner superblock not found\n");
			}
			return false;
		}
		uint8_t sb[1024];
		if (!ReadInner(inner_sb_offset, sizeof(sb), sb)) {
			return false;
		}
		PfsHeader h;
		if (!ParsePfsHeader(sb, &h)) {
			if (DebugEnabled()) {
				std::fprintf(stderr, "[pkg] inner superblock invalid\n");
			}
			return false;
		}
		inner_kind       = KindFromMode(h.mode);
		inner_block_size = h.block_size;
		if (DebugEnabled()) {
			std::fprintf(stderr,
			             "[pkg] inner sb=0x%llx mode=0x%x blocksize=0x%x dinodes=%lld "
			             "dinode_blocks=%lld inode_start=%lld\n",
			             static_cast<unsigned long long>(inner_sb_offset), h.mode, h.block_size,
			             static_cast<long long>(h.dinode_count),
			             static_cast<long long>(h.dinode_block_count),
			             static_cast<long long>(h.inode_block_start));
		}
		const size_t dsize = DinodeSize(inner_kind);
		const uint32_t per_block = inner_block_size / static_cast<uint32_t>(dsize);
		if (per_block == 0) {
			return false;
		}
		const uint64_t inode_table_off =
		    static_cast<uint64_t>(h.inode_block_start) * inner_block_size;
		const uint64_t needed_blocks =
		    (static_cast<uint64_t>(h.dinode_count) + per_block - 1) / per_block;
		const uint64_t table_blocks =
		    h.dinode_block_count > 0 ? static_cast<uint64_t>(h.dinode_block_count)
		                             : needed_blocks;
		if (inode_table_off + table_blocks * inner_block_size > total_uncompressed) {
			return false;
		}
		// Inode table blocks are packed one block at a time: per_block inodes per
		// inner_block_size block (the tail of each block is padding). Only the single
		// block case happened to look contiguous.
		inner_dinodes.resize(static_cast<size_t>(h.dinode_count));
		std::vector<uint8_t> inode_buf(inner_block_size);
		size_t               parsed = 0;
		for (uint64_t b = 0; b < table_blocks && parsed < inner_dinodes.size(); b++) {
			const uint64_t off = inode_table_off + b * inner_block_size;
			if (!ReadInner(off, inner_block_size, inode_buf.data())) {
				return false;
			}
			for (uint32_t j = 0; j < per_block && parsed < inner_dinodes.size(); j++) {
				inner_dinodes[parsed++] =
				    ParseDinode(inode_buf.data() + static_cast<size_t>(j) * dsize,
				                inner_kind);
			}
		}
		if (parsed != inner_dinodes.size()) {
			return false;
		}
		// Root inode may contain a "uroot" directory; expose that as the archive root.
		std::vector<Child> root_children;
		if (!ListInnerDir(0, &root_children)) {
			return false;
		}
		uint32_t uroot = 0;
		bool     has_uroot = false;
		for (const auto& ch : root_children) {
			if (ch.type == 3 && ch.name == "uroot") {
				uroot     = ch.ino;
				has_uroot = true;
				break;
			}
		}
		std::unordered_set<uint32_t> seen;
		if (has_uroot) {
			if (!WalkInnerDir(uroot, "", 1, &seen)) {
				return false;
			}
		} else {
			seen.insert(0);
			for (auto& ch : root_children) {
				if (ch.ino >= inner_dinodes.size()) {
					continue;
				}
				if (ch.type == 3) {
					AddNode(ch.name, false, 0, 0);
					if (!WalkInnerDir(ch.ino, ch.name, 1, &seen)) {
						return false;
					}
				} else if (ch.type == 2) {
					const Dinode& d = inner_dinodes[ch.ino];
					StoredFile    sf;
					sf.kind        = StoredFile::Kind::Inner;
					sf.size        = static_cast<uint64_t>(d.size);
					sf.inode_flags = d.flags;
					sf.compressed  = (d.flags & 0x1) != 0;
					sf.offset      = inner_kind == DinodeKind::Ppr
					                     ? static_cast<uint64_t>(d.data_offset)
					                     : static_cast<uint64_t>(d.db[0]) * inner_block_size;
					const uint64_t id = files.size() + 1;
					files.push_back(sf);
					AddNode(ch.name, true, sf.size, id);
				}
			}
		}
		if (DebugEnabled()) {
			std::fprintf(stderr, "[pkg] inner: %zu files, %zu nodes\n", files.size(),
			             nodes.size());
		}
		return !files.empty();
	}

	bool ParseCnt() {
		uint8_t hdr[0x60];
		if (cnt_offset == 0 || !ReadAt(cnt_offset, hdr, sizeof(hdr))) {
			return false;
		}
		if (hdr[0] != 0x7F || hdr[1] != 'C' || hdr[2] != 'N' || hdr[3] != 'T') {
			return false;
		}
		const uint32_t entry_count = LoadBe<uint32_t>(hdr + 0x10);
		const uint32_t table_off   = LoadBe<uint32_t>(hdr + 0x18);
		if (entry_count == 0 || entry_count > 65536) {
			return false;
		}
		std::vector<uint8_t> table(static_cast<size_t>(entry_count) * 0x20);
		if (!ReadAt(cnt_offset + table_off, table.data(), table.size())) {
			return false;
		}
		struct CntEntry {
			uint32_t id, name_off, flags1, flags2, data_off, data_size;
		};
		std::vector<CntEntry> entries(entry_count);
		for (uint32_t i = 0; i < entry_count; i++) {
			const uint8_t* e = table.data() + static_cast<size_t>(i) * 0x20;
			entries[i] = {LoadBe<uint32_t>(e + 0), LoadBe<uint32_t>(e + 4),
			              LoadBe<uint32_t>(e + 8), LoadBe<uint32_t>(e + 12),
			              LoadBe<uint32_t>(e + 16), LoadBe<uint32_t>(e + 20)};
		}
		const CntEntry* names_entry = nullptr;
		for (const auto& e : entries) {
			if (e.id == 0x0200) {
				names_entry = &e;
				break;
			}
		}
		if (names_entry == nullptr || names_entry->data_size == 0 ||
		    names_entry->data_size > (16U << 20)) {
			return false;
		}
		std::vector<uint8_t> names(names_entry->data_size);
		if (!ReadAt(cnt_offset + names_entry->data_off, names.data(), names.size())) {
			return false;
		}
		AddNode("sce_sys", false, 0, 0);
		size_t added = 0;
		for (const auto& e : entries) {
			if (e.name_off == 0 || e.name_off >= names.size()) {
				continue;
			}
			size_t end = e.name_off;
			while (end < names.size() && names[end] != 0) {
				end++;
			}
			if (end == e.name_off) {
				continue;
			}
			std::string name(reinterpret_cast<const char*>(names.data() + e.name_off),
			                 end - e.name_off);
			for (char& c : name) {
				if (c == '\\') {
					c = '/';
				}
			}
			name = NormalizePath(name);
			if (name.empty()) {
				continue;
			}
			if ((e.flags1 & 0x80000000U) != 0) {
				// Encrypted CNT entry: not readable in a debug package without its key.
				continue;
			}
			const std::string path = "sce_sys/" + name;
			StoredFile        sf;
			sf.kind   = StoredFile::Kind::Cnt;
			sf.size   = e.data_size;
			sf.offset = cnt_offset + e.data_off;
			const uint64_t id = files.size() + 1;
			files.push_back(sf);
			AddNode(path, true, sf.size, id);
			added++;
		}
		if (DebugEnabled()) {
			std::fprintf(stderr, "[pkg] CNT: %u entries, %zu named overlays\n", entry_count,
			             added);
		}
		return true;
	}
};

PkgArchive::PkgArchive(std::unique_ptr<Impl> impl): m_impl(std::move(impl)) {}
PkgArchive::~PkgArchive() = default;

std::unique_ptr<PkgArchive> PkgArchive::Open(const std::filesystem::path& path) {
	auto impl = std::make_unique<Impl>();
	if (!impl->io.Open(path)) {
		return {};
	}
	auto fail = [&](const char* why) -> std::unique_ptr<PkgArchive> {
		if (DebugEnabled()) {
			std::fprintf(stderr, "[pkg] open failed: %s\n", why);
		}
		return {};
	};
	int64_t size_signed = 0;
	if (!impl->io.Size(&size_signed)) {
		return fail("size");
	}
	if (size_signed < 0) {
		return fail("size");
	}
	const uint64_t file_size = static_cast<uint64_t>(size_signed);
	uint8_t        fih[0x100];
	if (!impl->ReadAt(0, fih, sizeof(fih))) {
		return fail("FIH header");
	}
	if (fih[0] != 0x7F || fih[1] != 'F' || fih[2] != 'I' || fih[3] != 'H') {
		return fail("not a finalized image (7FFIH) package");
	}
	const uint8_t signed_byte = fih[5];
	(void) signed_byte;
	uint64_t pfs_off  = LoadLe<uint64_t>(fih + 0x10);
	uint64_t pfs_size = LoadLe<uint64_t>(fih + 0x18);
	const uint64_t sb_abs = LoadLe<uint64_t>(fih + 0x20);
	impl->cnt_offset      = LoadLe<uint64_t>(fih + 0x58);
	if (pfs_off < 0x10000 || pfs_off >= file_size) {
		pfs_off = 0x10000;
	}
	if (pfs_size == 0 || pfs_size > file_size - pfs_off) {
		pfs_size = file_size - pfs_off;
	}
	auto read_outer_sb = [&](uint64_t abs, PfsHeader* h) -> bool {
		uint8_t buf[0x400];
		if (abs + sizeof(buf) > file_size || !impl->ReadAt(abs, buf, sizeof(buf))) {
			return false;
		}
		return ParsePfsHeader(buf, h);
	};
	uint64_t outer_sb_abs = sb_abs;
	if (outer_sb_abs < pfs_off || outer_sb_abs + 0x400 > file_size ||
	    !read_outer_sb(outer_sb_abs, &impl->outer_hdr)) {
		outer_sb_abs = pfs_off;
		if (!read_outer_sb(outer_sb_abs, &impl->outer_hdr)) {
			return fail("outer PFS superblock");
		}
	}
	// Plaintext/no-auth outer images have the PPRPLAIN-NOAUTH! seed marker (mode 0xD).
	static constexpr char kPlainSeed[16] = {'P', 'P', 'R', 'P', 'L', 'A', 'I', 'N',
	                                        '-', 'N', 'O', 'A', 'U', 'T', 'H', '!'};
	const bool seed_plain = std::memcmp(impl->outer_hdr.seed, kPlainSeed, 16) == 0;
	const bool mode_encrypted = (impl->outer_hdr.mode & 0x4) != 0;
	if (mode_encrypted && !seed_plain) {
		return fail("encrypted outer PFS is not supported yet (plaintext PPRPLAIN-NOAUTH! only)");
	}
	if (!impl->ParseOuter(pfs_off, pfs_size)) {
		return fail("outer PFS parsing");
	}
	if (impl->naps_file.stored_size == 0 || impl->naps_file.stored_size > (256ULL << 20)) {
		return fail("naps_pkg_layout.dat size");
	}
	std::vector<uint8_t> naps(static_cast<size_t>(impl->naps_file.stored_size));
	if (!impl->ReadOuterFile(impl->naps_file, 0, naps.data(), naps.size())) {
		return fail("read naps_pkg_layout.dat");
	}
	if (!impl->ParseNaps(naps)) {
		return fail("NAPS layout");
	}
	if (!impl->ParseInner()) {
		return fail("inner PFS");
	}
	// CNT metadata (param.json, icons, ...) is optional but normally present.
	if (!impl->ParseCnt()) {
		if (DebugEnabled()) {
			std::fprintf(stderr, "[pkg] warning: CNT metadata not parsed\n");
		}
	}
	if (DebugEnabled()) {
		std::fprintf(stderr, "[pkg] decoded span cache: %zu spans (%zu MiB)\n",
		             impl->cache_capacity,
		             static_cast<size_t>(impl->cache_capacity * 0x40000ULL / (1024ULL * 1024ULL)));
	}
	return std::unique_ptr<PkgArchive>(new PkgArchive(std::move(impl)));
}

std::optional<PkgArchive::Entry> PkgArchive::Find(std::string_view member) const {
	const std::string key = NormalizePath(member);
	if (key.empty()) {
		return Entry {0, 0, false};
	}
	auto it = m_impl->nodes.find(key);
	if (it == m_impl->nodes.end()) {
		const auto actual = m_impl->lower_paths.find(LowerAscii(key));
		if (actual == m_impl->lower_paths.end()) {
			return {};
		}
		it = m_impl->nodes.find(actual->second);
		if (it == m_impl->nodes.end()) {
			return {};
		}
	}
	return Entry {it->second.id, it->second.size, it->second.is_file};
}

std::vector<PkgArchive::DirEntry> PkgArchive::List(std::string_view member) const {
	std::string prefix = NormalizePath(member);
	if (!prefix.empty()) {
		const auto actual = m_impl->lower_paths.find(LowerAscii(prefix));
		if (actual != m_impl->lower_paths.end()) {
			prefix = actual->second;
		}
	}
	std::vector<DirEntry> out;
	for (const auto& [path, node] : m_impl->nodes) {
		if (prefix.empty()) {
			if (path.find('/') == std::string::npos && !path.empty()) {
				out.push_back({path, node.is_file});
			}
		} else {
			if (path.size() <= prefix.size() + 1 || path.compare(0, prefix.size(), prefix) != 0 ||
			    path[prefix.size()] != '/') {
				continue;
			}
			const std::string rest = path.substr(prefix.size() + 1);
			if (rest.find('/') == std::string::npos) {
				out.push_back({rest, node.is_file});
			}
		}
	}
	std::sort(out.begin(), out.end(),
	          [](const DirEntry& a, const DirEntry& b) { return a.name < b.name; });
	return out;
}

uint64_t PkgArchive::Read(uint64_t id, uint64_t offset, uint32_t size, void* data) {
	const bool stats = StatsEnabled();
	uint64_t   result = 0;
	if (id != 0 && id <= m_impl->files.size() && data != nullptr && size != 0) {
		const auto& sf = m_impl->files[static_cast<size_t>(id - 1)];
		if (offset < sf.size) {
			const uint32_t take =
			    static_cast<uint32_t>(std::min<uint64_t>(size, sf.size - offset));
			if (sf.kind == StoredFile::Kind::Inner) {
				if (!sf.compressed && m_impl->ReadInner(sf.offset + offset, take, data)) {
					result = take;
				}
			} else if (m_impl->ReadAt(sf.offset + offset, data, take)) {
				result = take;
			}
		}
	}
	if (stats) {
		Stats().read_calls.fetch_add(1, std::memory_order_relaxed);
		Stats().read_bytes.fetch_add(result, std::memory_order_relaxed);
		StatsMaybePrint();
	}
	return result;
}

} // namespace Common
