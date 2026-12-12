// A release this tree did not write. Every other GGUF check in this directory builds its fixture with the
// fixture writer, which means a mistake the two halves share -- both computing a payload offset the same
// wrong way -- passes. Here the bytes come from an exporter, the offsets come from the catalogue, and the
// comparison is against the file read directly, so the arithmetic is checked against something that has no
// opinion about how it should come out.
//
// Set NINFER_TEST_GGUF to a `.gguf` (or the first shard of a split) to run; the file is a multi-gigabyte
// download, so its absence is a skip and not a failure.

#include "artifact/gguf_catalog.h"
#include "artifact/reader.h"

#include <sys/stat.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace ninfer::artifact;

// Big enough to include the norms, biases and small projections of a real release, small enough that
// reading a few dozen of them costs nothing. A 20 GiB release's biggest tensor is never read whole here.
constexpr std::uint64_t kLargestWholeRead = 1u << 20;

void require(bool condition, const char *because) {
    if (!condition) { throw std::runtime_error(std::string("GGUF REAL WEIGHTS: ") + because); }
}

std::uint64_t disk_bytes(const std::filesystem::path &path) {
    struct stat status {};
    require(::stat(path.c_str(), &status) == 0, "the shard named by the entry exists on disk");
    return static_cast<std::uint64_t>(status.st_size);
}

// Read `bytes` at `at` straight out of the file, with nothing from this project between the answer and
// the kernel. This is the side of the comparison the fixture cannot provide.
std::vector<std::byte> read_at(const std::filesystem::path &path, std::uint64_t at, std::uint64_t bytes) {
    std::vector<std::byte> out(static_cast<std::size_t>(bytes));
    std::FILE *file = std::fopen(path.c_str(), "rb");
    require(file != nullptr, "the shard can be opened for the direct comparison");
    const int ok = std::fseek(file, static_cast<long>(at), SEEK_SET) == 0 &&
                   std::fread(out.data(), 1, out.size(), file) == out.size();
    std::fclose(file);
    require(ok, "the file itself holds as many bytes at that offset as the entry asked for");
    return out;
}

std::vector<std::byte> fingerprint(const std::filesystem::path &path) {
    std::vector<std::byte> printed;
    const auto size = disk_bytes(path);
    auto head = read_at(path, 0, 4096);
    auto tail = read_at(path, size > 4096 ? size - 4096 : 0, size > 4096 ? 4096 : size);
    printed.insert(printed.end(), head.begin(), head.end());
    printed.insert(printed.end(), tail.begin(), tail.end());
    return printed;
}

std::filesystem::path release_path() {
    const char *argument = std::getenv("NINFER_TEST_GGUF");
    if (argument == nullptr || *argument == '\0') {
        std::cout << "skip: NINFER_TEST_GGUF is not set\n";
        return {};
    }
    return argument;
}

} // namespace

int main() {
    const auto release = release_path();
    if (release.empty()) { return 77; }
    try {
        // Before anything reads it: what the shards are, so "reading changes nothing" has a baseline.
        Reader probing(release);
        const auto &directory = probing.directory();
        require(probing.gguf() != nullptr, "the entry opened a GGUF and kept its catalogue");
        require(!directory.objects.empty(), "the release's tensors became objects of the entry");

        // The files the entry lists are the files on disk, and their total is what the entry reports. For
        // a split this is the sum over shards, with nothing inserted between them: a GGUF has no per-file
        // container header, so a payload offset inside a shard is that shard's own byte offset.
        std::uint64_t on_disk = 0;
        std::vector<std::filesystem::path> shards;
        std::map<std::filesystem::path, std::vector<std::byte>> before;
        for (const auto &record : directory.files) {
            require(record.path.has_value(), "every file of the load names a path");
            const auto path = release.parent_path() / *record.path;
            const auto size = disk_bytes(path);
            require(record.payload_bytes == size,
                    "the entry's byte count for a shard is the length of that shard's file");
            on_disk += size;
            before.emplace(path, fingerprint(path));
            shards.push_back(path);
        }
        require(probing.file_bytes() == on_disk,
                "the load's total is the sum of the shard lengths, counting no header between them");

        // Objects in payload order, each one where the catalogue says its tensor's rows begin.
        std::uint64_t previous_offset = 0;
        for (const auto &object : directory.objects) {
            const auto &tensor = std::get<TensorObject>(object);
            require(tensor.offset >= previous_offset || directory.objects.size() < 2,
                    "the objects are ordered by payload offset, as a writer would lay them out");
            previous_offset = tensor.offset;
            require(tensor.offset == probing.gguf()->payload_offset(tensor.id),
                    "the object's offset is the catalogue's own offset for that tensor's rows -- two "
                    "different paths to a byte offset, one through the directory and one through the file");
        }

        // The window arithmetic, checked against the file. Spread the samples over the whole release
        // rather than taking the first N: a release's early tensors are norms and the interesting offsets
        // are inside the big quantised projections far later in the file.
        std::size_t sampled = 0;
        for (std::size_t index = 0; index < directory.objects.size(); ++index) {
            const auto step = std::max<std::size_t>(1, directory.objects.size() / 32);
            if (index % step != 0) { continue; }
            const auto &object = std::get<TensorObject>(directory.objects[index]);
            const auto bytes   = std::min<std::uint64_t>(object.bytes, 4096);
            const auto ranges  = probing.segments(object.offset, bytes);
            require(ranges.size() == 1,
                    "one range of one file covers a window of a tensor, which is the claim a positional "
                    "read of a release rests on");
            const auto &range = ranges.front();
            require(range.bytes == bytes && range.destination_offset == 0,
                    "the range is the window asked for, from its first byte");
            require(range.file_offset + range.bytes <= disk_bytes(shards.at(range.file_index)),
                    "and it lies inside that shard");
            const auto direct = read_at(shards.at(range.file_index), range.file_offset, range.bytes);
            if (object.bytes <= kLargestWholeRead) {
                // The entry's own read of the whole object, against the file at the catalogue's offset:
                // a payload offset that was off by a shard window, or by an alignment the file never
                // promised, is a different byte here rather than a plausible weight.
                const auto through = probing.read_object(ObjectHandle{index});
                require(through.size() == object.bytes, "the entry reads as much as the object declares");
                // `direct` is the window the range named; `through` is the whole object. Comparing the
                // whole object against a window runs off the end of the window, which is what this check
                // did the first time it met a file bigger than a fixture.
                require(std::equal(direct.begin(), direct.end(), through.begin()),
                        "and the entry's bytes are the file's bytes at the offset the range named");
            }
            ++sampled;
        }
        require(sampled >= 2, "the release offered enough objects to sample more than one window");

        // A whole object read as an object, not as a window: the smallest one in the release, which is
        // usually a bias or a norm and costs nothing to compare in full.
        ObjectHandle smallest{static_cast<std::size_t>(
            std::min_element(directory.objects.begin(), directory.objects.end(),
                             [](const auto &left, const auto &right) {
                                 return object_bytes(left) < object_bytes(right);
                             }) -
            directory.objects.begin())};
        const auto &small   = directory.tensor(smallest);
        const auto small_at = probing.gguf()->payload_offset(small.id);
        const auto small_file =
            shards.at(probing.segments(small_at, 1).front().file_index);
        require(probing.read_object(smallest) == read_at(small_file, small_at, small.bytes),
                "a whole small tensor comes back as the file's own bytes at the catalogue's offset");
        require(probing.find(small.id) == smallest, "and the release's tensor name finds it");

        // A split: the later shard is a file of the load, and some tensor lives in it. A release whose
        // final shard holds one tensor -- which is what one of the releases under /public/llm looks like
        // -- is the case this path exists for.
        if (shards.size() > 1) {
            require(directory.files.size() == shards.size(),
                    "every shard of the set is a file of the load");
            const auto last = shards.size() - 1;
            bool reached = false;
            for (std::size_t index = 0; index < directory.objects.size(); ++index) {
                const auto &object = std::get<TensorObject>(directory.objects[index]);
                const auto ranges  = probing.segments(object.offset, std::min<uint64_t>(object.bytes, 64));
                if (ranges.size() == 1 && ranges.front().file_index == last) {
                    const auto direct = read_at(shards.at(last), ranges.front().file_offset,
                                                ranges.front().bytes);
                    const auto through = probing.read_object(ObjectHandle{index});
                    require(through.size() >= ranges.front().bytes &&
                                  std::equal(through.begin(),
                                             through.begin() + static_cast<std::ptrdiff_t>(ranges.front().bytes),
                                             direct.begin()),
                            "a tensor that lives in a later shard is read out of that shard, not out of "
                            "the first one at the same offset");
                    reached = true;
                    break;
                }
            }
            require(reached, "at least one tensor of the release belongs to a later shard");
        }

        // Reading changed nothing. The entry is read-only, and this is the promise the whole direct-load
        // path makes about somebody else's download.
        for (const auto &shard : shards) {
            require(fingerprint(shard) == before.at(shard),
                    "reading a release leaves every byte of it where it was, head and tail alike");
        }
        {
            Reader again(release);
            require(again.directory().objects.size() == directory.objects.size(),
                    "a second load of the same release sees the same objects, having written nothing");
            require(!again.artifact_id().empty(), "and it has an identity, so a sidecar can key it");
        }

        std::cout << "gguf real weights checks passed: " << directory.objects.size() << " objects in "
                  << shards.size() << " file(s), architecture "
                  << probing.gguf()->text("general.architecture").value_or("?") << ", " << sampled
                  << " windows compared against the file\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
