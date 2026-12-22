#include "shard.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string_view>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {
constexpr char MAGIC[8] = {'L', 'X', 'S', 'H', 'A', 'R', 'D', '1'};
constexpr uint32_t SHARD_FORMAT_VERSION = 1;
constexpr size_t HEADER_SIZE = sizeof(MAGIC) + sizeof(uint32_t);
constexpr size_t FOOTER_SIZE = 6 * sizeof(uint64_t) + sizeof(MAGIC);

[[noreturn]] void corrupt(const std::string& what) {
    throw std::runtime_error("index shard: corrupt or truncated file (" + what + ")");
}

void put_varint(std::string& out, uint64_t value) {
    while (value >= 0x80) {
        out.push_back(static_cast<char>((value & 0x7F) | 0x80));
        value >>= 7;
    }
    out.push_back(static_cast<char>(value));
}

uint64_t get_varint(const uint8_t*& p, const uint8_t* end) {
    uint64_t value = 0;
    for (int shift = 0; shift < 64; shift += 7) {
        if (p >= end) corrupt("a number runs past the end of its list");
        const uint8_t byte = *p++;
        value |= static_cast<uint64_t>(byte & 0x7F) << shift;
        if ((byte & 0x80) == 0) return value;
    }
    corrupt("a number is too long");
}

// Moves p past n varints.
void skip_varints(const uint8_t*& p, const uint8_t* end, uint64_t n) {
    while (n > 0) {
        if (p >= end) corrupt("positions run past the end of their list");
        if ((*p++ & 0x80) == 0) n--;
    }
}

template <typename T>
T read_fixed(const uint8_t* p) {
    T value;
    std::memcpy(&value, p, sizeof(T));
    return value;
}

int to_int(uint64_t value, const char* what) {
    if (value > static_cast<uint64_t>(std::numeric_limits<int>::max())) corrupt(what);
    return static_cast<int>(value);
}
}  // namespace


// ===== Writing =====

ShardWriter::ShardWriter(const std::string& file) : out(file, std::ios::binary), path(file) {
    if (!out) throw std::runtime_error("ShardWriter: cannot write " + file);
    write(MAGIC, sizeof(MAGIC));
    write(&SHARD_FORMAT_VERSION, sizeof(SHARD_FORMAT_VERSION));
}

void ShardWriter::write(const void* data, size_t n) {
    out.write(static_cast<const char*>(data), static_cast<std::streamsize>(n));
    offset += n;
}

void ShardWriter::write(const std::string& bytes) { write(bytes.data(), bytes.size()); }

void ShardWriter::add_word(const std::string& word, const PostingList& list) {
    if (!words.empty() && word <= last_word) {
        throw std::invalid_argument("ShardWriter::add_word: words must come in increasing order ('" + word +
                                    "' after '" + last_word + "')");
    }
    if (list.source) throw std::invalid_argument("ShardWriter::add_word: the list's positions are not in memory");
    const size_t df = list.doc_ids.size();
    if (df == 0) return;

    // The positions first, to know where each block of documents starts in them.
    std::string positions;
    std::vector<uint64_t> block_starts;
    for (size_t i = 0; i < df; ++i) {
        if (i % SHARD_POSITION_BLOCK == 0) block_starts.push_back(positions.size());
        PositionSpan span = list.span(i);
        int previous = -1;
        for (int p : span) {
            if (p <= previous) throw std::invalid_argument("ShardWriter::add_word: positions must increase");
            put_varint(positions, previous < 0 ? static_cast<uint64_t>(p) : static_cast<uint64_t>(p - previous));
            previous = p;
        }
    }

    buffer.clear();
    put_varint(buffer, df);
    for (size_t b = 1; b < block_starts.size(); ++b) put_varint(buffer, block_starts[b] - block_starts[b - 1]);
    if (list.doc_ids[0] < 0) throw std::invalid_argument("ShardWriter::add_word: negative doc id");
    put_varint(buffer, static_cast<uint64_t>(list.doc_ids[0]));
    for (size_t i = 1; i < df; ++i) {
        if (list.doc_ids[i] <= list.doc_ids[i - 1]) throw std::invalid_argument("ShardWriter: doc ids must increase");
        put_varint(buffer, static_cast<uint64_t>(list.doc_ids[i] - list.doc_ids[i - 1]));
    }
    for (size_t i = 0; i < df; ++i) put_varint(buffer, static_cast<uint64_t>(list.frequency(i)));

    words.push_back(word);
    list_offsets.push_back(offset);
    last_word = word;
    write(buffer);
    write(positions);
}

void ShardWriter::finish(const std::vector<int>& doc_ids, const std::vector<int>& doc_lengths, double total_length) {
    if (doc_ids.size() != doc_lengths.size()) throw std::invalid_argument("ShardWriter::finish: sizes differ");
    const uint64_t postings_end = offset;

    const uint64_t documents_offset = offset;
    const uint64_t n_docs = doc_ids.size();
    write(&n_docs, sizeof(n_docs));
    if (n_docs > 0) {
        write(doc_ids.data(), n_docs * sizeof(int));
        write(doc_lengths.data(), n_docs * sizeof(int));
    }
    write(&total_length, sizeof(total_length));

    const uint64_t dictionary_offset = offset;
    std::vector<uint64_t> block_offsets;
    for (size_t w = 0; w < words.size(); ++w) {
        if (w % SHARD_DICTIONARY_BLOCK == 0) block_offsets.push_back(offset);
        buffer.clear();
        put_varint(buffer, words[w].size());
        buffer += words[w];
        put_varint(buffer, w % SHARD_DICTIONARY_BLOCK == 0 ? 0 : list_offsets[w] - list_offsets[w - 1]);
        write(buffer);
    }

    const uint64_t sparse_offset = offset;
    for (size_t b = 0; b < block_offsets.size(); ++b) {
        const std::string& first = words[b * SHARD_DICTIONARY_BLOCK];
        const uint32_t length = static_cast<uint32_t>(first.size());
        write(&length, sizeof(length));
        write(first);
        write(&block_offsets[b], sizeof(uint64_t));
        write(&list_offsets[b * SHARD_DICTIONARY_BLOCK], sizeof(uint64_t));
    }

    const uint64_t n_words = words.size(), n_blocks = block_offsets.size();
    for (uint64_t value : {documents_offset, dictionary_offset, sparse_offset, postings_end, n_words, n_blocks}) {
        write(&value, sizeof(value));
    }
    write(MAGIC, sizeof(MAGIC));
    out.close();
    if (!out) throw std::runtime_error("ShardWriter: writing " + path + " failed (disk full?)");
}


// ===== Mapping a file =====

#ifdef _WIN32
MappedFile::MappedFile(const std::string& path) {
    HANDLE file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + path);
    LARGE_INTEGER size;
    if (!GetFileSizeEx(file, &size) || size.QuadPart == 0) {
        CloseHandle(file);
        throw std::runtime_error("cannot read the size of " + path + " (or it is empty)");
    }
    HANDLE mapping = CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    void* view = mapping ? MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0) : nullptr;
    if (!view) {
        if (mapping) CloseHandle(mapping);
        CloseHandle(file);
        throw std::runtime_error("cannot map " + path + " into memory");
    }
    file_handle = file;
    mapping_handle = mapping;
    bytes = static_cast<const uint8_t*>(view);
    length = static_cast<size_t>(size.QuadPart);
}

MappedFile::~MappedFile() {
    if (bytes) UnmapViewOfFile(bytes);
    if (mapping_handle) CloseHandle(static_cast<HANDLE>(mapping_handle));
    if (file_handle) CloseHandle(static_cast<HANDLE>(file_handle));
}
#else
MappedFile::MappedFile(const std::string& path) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open " + path);
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size == 0) {
        close(fd);
        throw std::runtime_error("cannot read the size of " + path + " (or it is empty)");
    }
    void* view = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (view == MAP_FAILED) throw std::runtime_error("cannot map " + path + " into memory");
    bytes = static_cast<const uint8_t*>(view);
    length = static_cast<size_t>(st.st_size);
}

MappedFile::~MappedFile() {
    if (bytes) munmap(const_cast<uint8_t*>(bytes), length);
}
#endif


// ===== Reading =====

ShardReader::ShardReader(const std::string& path) : file_path(path), file(std::make_unique<MappedFile>(path)) {
    const uint8_t* data = file->data();
    const size_t size = file->size();
    if (size < HEADER_SIZE + FOOTER_SIZE || std::memcmp(data, MAGIC, sizeof(MAGIC)) != 0 ||
        std::memcmp(data + size - sizeof(MAGIC), MAGIC, sizeof(MAGIC)) != 0) {
        throw std::runtime_error(path + " is not an index shard (or it is truncated)");
    }
    const uint32_t version = read_fixed<uint32_t>(data + sizeof(MAGIC));
    if (version != SHARD_FORMAT_VERSION) {
        throw std::runtime_error(path + ": unsupported shard format version " + std::to_string(version));
    }

    const uint8_t* footer = data + size - FOOTER_SIZE;
    const uint64_t documents_offset = read_fixed<uint64_t>(footer);
    dictionary_offset = read_fixed<uint64_t>(footer + 8);
    const uint64_t sparse_offset = read_fixed<uint64_t>(footer + 16);
    sparse_start = sparse_offset;
    postings_end = read_fixed<uint64_t>(footer + 24);
    words = read_fixed<uint64_t>(footer + 32);
    const uint64_t n_blocks = read_fixed<uint64_t>(footer + 40);
    const uint64_t footer_offset = size - FOOTER_SIZE;
    if (!(HEADER_SIZE <= postings_end && postings_end <= documents_offset && documents_offset <= dictionary_offset &&
          dictionary_offset <= sparse_offset && sparse_offset <= footer_offset) ||
        n_blocks != (words + SHARD_DICTIONARY_BLOCK - 1) / SHARD_DICTIONARY_BLOCK) {
        corrupt("footer");
    }

    // The documents.
    if (dictionary_offset - documents_offset < sizeof(uint64_t) + sizeof(double)) corrupt("documents");
    const uint64_t n_docs = read_fixed<uint64_t>(data + documents_offset);
    if (n_docs > (dictionary_offset - documents_offset) / (2 * sizeof(int)) ||
        documents_offset + sizeof(uint64_t) + n_docs * 2 * sizeof(int) + sizeof(double) != dictionary_offset) {
        corrupt("documents");
    }
    const uint8_t* p = data + documents_offset + sizeof(uint64_t);
    ids.resize(n_docs);
    lengths.resize(n_docs);
    if (n_docs > 0) {
        std::memcpy(ids.data(), p, n_docs * sizeof(int));
        std::memcpy(lengths.data(), p + n_docs * sizeof(int), n_docs * sizeof(int));
    }
    length_sum = read_fixed<double>(p + 2 * n_docs * sizeof(int));
    for (size_t i = 1; i < ids.size(); ++i) {
        if (ids[i] <= ids[i - 1]) corrupt("doc ids not increasing");
    }

    // The sparse dictionary.
    p = data + sparse_offset;
    const uint8_t* sparse_end = data + footer_offset;
    block_first_words.reserve(n_blocks);
    block_offsets.reserve(n_blocks);
    block_first_lists.reserve(n_blocks);
    for (uint64_t b = 0; b < n_blocks; ++b) {
        if (sparse_end - p < 4) corrupt("sparse dictionary");
        const uint32_t length = read_fixed<uint32_t>(p);
        p += 4;
        if (static_cast<uint64_t>(sparse_end - p) < length + 16ULL) corrupt("sparse dictionary");
        block_first_words.emplace_back(reinterpret_cast<const char*>(p), length);
        p += length;
        block_offsets.push_back(read_fixed<uint64_t>(p));
        block_first_lists.push_back(read_fixed<uint64_t>(p + 8));
        p += 16;
        if (block_offsets.back() < dictionary_offset || block_offsets.back() >= sparse_offset ||
            block_first_lists.back() < HEADER_SIZE || block_first_lists.back() >= postings_end) {
            corrupt("sparse dictionary");
        }
    }
}

std::pair<const uint8_t*, const uint8_t*> ShardReader::find(const std::string& word) const {
    const std::pair<const uint8_t*, const uint8_t*> none{nullptr, nullptr};
    auto it = std::upper_bound(block_first_words.begin(), block_first_words.end(), word);
    if (it == block_first_words.begin()) return none;
    const size_t b = static_cast<size_t>(it - block_first_words.begin()) - 1;

    const uint8_t* data = file->data();
    const uint8_t* p = data + block_offsets[b];
    // The dictionary block ends where the next one starts (the last block, where the sparse dictionary starts).
    const uint8_t* block_end = data + (b + 1 < block_offsets.size() ? block_offsets[b + 1] : sparse_start);
    const uint64_t in_block = std::min<uint64_t>(SHARD_DICTIONARY_BLOCK, words - b * SHARD_DICTIONARY_BLOCK);
    const std::string_view target(word);

    uint64_t list_offset = block_first_lists[b];
    for (uint64_t k = 0; k < in_block; ++k) {
        const uint64_t length = get_varint(p, block_end);
        if (static_cast<uint64_t>(block_end - p) < length) corrupt("dictionary");
        const std::string_view entry(reinterpret_cast<const char*>(p), length);
        p += length;
        list_offset += get_varint(p, block_end);
        if (entry < target) continue;
        if (entry > target) return none;

        // Found: the list ends where the next word's starts (or where the postings end).
        uint64_t next;
        if (k + 1 < in_block) {
            const uint64_t next_length = get_varint(p, block_end);
            if (static_cast<uint64_t>(block_end - p) < next_length) corrupt("dictionary");
            p += next_length;
            next = list_offset + get_varint(p, block_end);
        } else {
            next = b + 1 < block_first_lists.size() ? block_first_lists[b + 1] : postings_end;
        }
        if (next <= list_offset || next > postings_end) corrupt("dictionary offsets");
        return {data + list_offset, data + next};
    }
    return none;
}


// ===== Decoding a list =====

void append_shard_list(const std::shared_ptr<const ShardReader>& shard, const uint8_t* begin, const uint8_t* end,
                       PostingList& list, ShardPositions& source) {
    const uint8_t* p = begin;
    const uint64_t df = get_varint(p, end);
    if (df == 0 || df > static_cast<uint64_t>(end - begin)) corrupt("document count");
    const size_t n_blocks = static_cast<size_t>((df + SHARD_POSITION_BLOCK - 1) / SHARD_POSITION_BLOCK);

    ShardPositions::Part part;
    part.first = list.doc_ids.size();
    part.shard = shard;
    part.block_starts.resize(n_blocks, 0);
    for (size_t b = 1; b < n_blocks; ++b) part.block_starts[b] = part.block_starts[b - 1] + get_varint(p, end);

    list.doc_ids.reserve(list.doc_ids.size() + df);
    list.ends.reserve(list.ends.size() + df);
    int doc = to_int(get_varint(p, end), "doc id");
    if (!list.doc_ids.empty() && doc <= list.doc_ids.back()) {
        throw std::runtime_error("index shards: " + shard->path() + " does not follow the previous shard's documents");
    }
    list.doc_ids.push_back(doc);
    for (uint64_t i = 1; i < df; ++i) {
        const uint64_t gap = get_varint(p, end);
        if (gap == 0) corrupt("doc ids not increasing");
        doc = to_int(static_cast<uint64_t>(doc) + gap, "doc id");
        list.doc_ids.push_back(doc);
    }
    uint64_t total = list.ends.empty() ? 0 : list.ends.back();
    for (uint64_t i = 0; i < df; ++i) {
        const uint64_t frequency = get_varint(p, end);
        if (frequency == 0) corrupt("zero frequency");
        total += frequency;
        if (total > UINT32_MAX) throw std::length_error("index shards: a word has more than 2^32 - 1 positions");
        list.ends.push_back(static_cast<uint32_t>(total));
    }
    part.positions = p;
    part.end = end;
    if (part.block_starts.back() > static_cast<uint64_t>(end - p)) corrupt("position blocks");
    source.parts.push_back(std::move(part));
}

void ShardPositions::decode(const PostingList& list, size_t i, std::vector<int>& out) const {
    // The part that holds document i: the last one that starts at or before it.
    auto it = std::upper_bound(parts.begin(), parts.end(), i,
                               [](size_t index, const Part& part) { return index < part.first; });
    const Part& part = *(it - 1);
    const size_t local = i - part.first;
    const size_t block = local / SHARD_POSITION_BLOCK;
    const uint8_t* p = part.positions + part.block_starts[block];
    for (size_t j = part.first + block * SHARD_POSITION_BLOCK; j < i; ++j) {
        skip_varints(p, part.end, static_cast<uint64_t>(list.frequency(j)));
    }
    const int n = list.frequency(i);
    out.resize(static_cast<size_t>(n));
    uint64_t position = 0;
    for (int k = 0; k < n; ++k) {
        position = (k == 0) ? get_varint(p, part.end) : position + get_varint(p, part.end);
        out[static_cast<size_t>(k)] = to_int(position, "position");
    }
}
