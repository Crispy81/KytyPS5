// Kept out of archive.cpp so the statically linked emulator does not pull in the writer and the
// zstd compressor.
#include "common/archive.h"

#include "common/stringUtils.h"

#include <algorithm>
#include <memory>
#include <string>
#include <vector>
#include <zarchive/zarchivewriter.h>

namespace Common {

bool PackArchive(const std::filesystem::path& directory, const std::filesystem::path& archive,
                 const std::function<bool(uint64_t done, uint64_t total)>& progress) {
	namespace fs = std::filesystem;
	struct Output {
		File file;
		bool ok = true;
	} output;
	// Create the archive before walking, so a re-run started while a cancelled pack is still
	// walking sees it exists instead of losing its archive to that pack's cleanup.
	if (!output.file.Create(archive)) {
		return false;
	}
	struct Entry {
		fs::path    path;
		std::string name; // Inside the new archive.
		uint64_t    size;
		bool        is_file;
	};
	std::vector<Entry> entries;
	uint64_t           total = 0;
	std::error_code    error;
	// The source is a folder, or an archive such as a PS5 package (.pkg) converted to .zar.
	const bool                     from_archive = IsSupportedArchive(directory);
	std::shared_ptr<ArchiveReader> source; // Keeps the archive's index open while packing.
	if (from_archive) {
		source = OpenArchive(directory);
		output.ok = source != nullptr;
		std::vector<std::string> pending {std::string {}};
		while (output.ok && !pending.empty()) {
			const auto folder = std::move(pending.back());
			pending.pop_back();
			for (const auto& child: GetArchiveDirEntries(MakeArchivePath(directory, folder))) {
				if (child.name.empty() || child.name == "." || child.name == "..") {
					continue;
				}
				const auto name = folder.empty() ? child.name : folder + "/" + child.name;
				const auto path = MakeArchivePath(directory, name);
				uint64_t   size = 0;
				if (child.is_file) {
					const auto info = GetArchiveInfo(path);
					output.ok       = output.ok && info.has_value();
					size            = info ? info->size : 0;
				} else {
					pending.push_back(name);
				}
				entries.push_back({path, name, size, child.is_file});
				total += size;
			}
		}
		// Folders before the files in them.
		std::stable_sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
			return !a.is_file && b.is_file;
		});
	} else {
		// Follow directory links, as the emulator does when it runs the folder.
		fs::recursive_directory_iterator it(directory,
		                                    fs::directory_options::follow_directory_symlink, error);
		for (; !error && it != fs::end(it); it.increment(error)) {
			const bool is_file = !it->is_directory(error);
			const auto size    = is_file && !error ? it->file_size(error) : 0;
			if (error) {
				break;
			}
			entries.push_back({it->path(),
			                   PathToGenericString(it->path().lexically_relative(directory)), size,
			                   is_file});
			total += size;
		}
		output.ok = !error;
	}
	ZArchiveWriter writer(
	    [](int32_t, void*) {},
	    [](const void* data, size_t size, void* opaque) {
		    auto&    out     = *static_cast<Output*>(opaque);
		    uint32_t written = 0;
		    out.file.Write(data, static_cast<uint32_t>(size), &written);
		    out.ok = out.ok && written == size;
	    },
	    &output);
	std::vector<uint8_t> buffer(1u << 20u);
	uint64_t             done = 0;
	for (size_t index = 0; output.ok && index < entries.size(); index++) {
		const auto&                  entry = entries[index];
		const auto&                  name  = entry.name;
		File                         input;
		std::unique_ptr<ArchiveFile> archive_input;
		if (entry.is_file && from_archive) {
			archive_input = OpenArchiveFile(entry.path);
		}
		output.ok = entry.is_file ? writer.StartNewFile(name.c_str()) &&
		                                (from_archive ? archive_input != nullptr
		                                              : input.Open(entry.path, File::Mode::Read))
		                          : writer.MakeDir(name.c_str());
		for (uint64_t left = entry.size; output.ok && left != 0;) {
			uint32_t   read  = 0;
			const auto chunk = static_cast<uint32_t>(std::min<uint64_t>(left, buffer.size()));
			if (archive_input != nullptr) {
				archive_input->Read(buffer.data(), chunk, &read);
			} else {
				input.Read(buffer.data(), chunk, &read);
			}
			writer.AppendData(buffer.data(), read);
			done += read;
			left -= read;
			output.ok = output.ok && read != 0 && progress(done, total);
		}
	}
	if (output.ok) {
		writer.Finalize();
	}
	output.ok = output.ok && output.file.Flush();
	output.file.Close();
	if (!output.ok) {
		File::DeleteFile(archive);
	}
	return output.ok;
}

} // namespace Common
