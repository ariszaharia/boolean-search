#pragma once
// Index shards on disk, for corpora too big for memory (MS MARCO V2.1: 113.5 million segments).
//
// A shard is the index of a run of consecutive documents, written once (ShardWriter, from InvertedIndex::save_shard)
// and then read in place (ShardReader): the file is mapped into memory and the operating system reads from disk only
// the parts a query touches. A word's list for the whole corpus is its lists in the shards, one after another
// (the shards hold increasing, disjoint runs of doc ids), so the shards never need to be merged.
//
// Everything is stored exactly (no information is lost): numbers are written as varints (7 bits per byte, the high
// bit set on every byte but the last), doc ids and positions as the differences between neighbours.
//
// File layout (all fixed-size numbers little-endian):
//   "LXSHARD1"  u32 version
//   postings    for every word, in increasing byte order of the words:
//                 df, then (blocks - 1) varints: the byte offset of each block of 128 documents in the positions
//                 (block 0 starts at 0), relative to the previous block,
//                 df doc ids (the first as it is, the others as the difference from the previous),
//                 df frequencies,
//                 the positions of every document (the first as it is, the others as the difference)
//   documents   u64 n, then n doc ids (i32), n lengths (i32), f64 total length
//   dictionary  blocks of 64 words: per word its length, its bytes, and where its list starts, relative to the
//               previous word's (to the block's first list for the block's first word)
//   sparse      per dictionary block: u32 length and bytes of its first word, u64 block offset, u64 offset of its
//               first list
//   footer      u64 offsets of documents, dictionary, sparse, the end of the postings; u64 words, u64 blocks;
//               "LXSHARD1"
#include <cstdint>
#include <fstream>
#include <memory>
#include <string>
#include <vector>
#include "types.hpp"

constexpr size_t SHARD_POSITION_BLOCK = 128;   // documents per block of positions
constexpr size_t SHARD_DICTIONARY_BLOCK = 64;  // words per dictionary block

class ShardWriter {
public:
    explicit ShardWriter(const std::string& path);
    // Adds one word's list. Words must come in strictly increasing byte order; doc ids must not be negative.
    void add_word(const std::string& word, const PostingList& list);
    // Writes the documents, the dictionary and the footer, and closes the file.
    void finish(const std::vector<int>& doc_ids, const std::vector<int>& doc_lengths, double total_length);

private:
    std::ofstream out;
    std::string path;
    uint64_t offset = 0;                     // bytes written so far
    std::vector<std::string> words;          // every word added, in order
    std::vector<uint64_t> list_offsets;      // where each word's list starts
    std::string last_word;
    std::string buffer;

    void write(const std::string& bytes);
    void write(const void* data, size_t n);
};

// A file mapped into memory, read-only.
class MappedFile {
public:
    explicit MappedFile(const std::string& path);
    ~MappedFile();
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    const uint8_t* data() const { return bytes; }
    size_t size() const { return length; }

private:
    const uint8_t* bytes = nullptr;
    size_t length = 0;
#ifdef _WIN32
    void* file_handle = nullptr;
    void* mapping_handle = nullptr;
#endif
};

class ShardReader {
public:
    explicit ShardReader(const std::string& path);

    const std::string& path() const { return file_path; }
    // The shard's documents, increasing, and their lengths in words.
    const std::vector<int>& doc_ids() const { return ids; }
    const std::vector<int>& doc_lengths() const { return lengths; }
    double total_length() const { return length_sum; }
    uint64_t n_words() const { return words; }

    // The bytes of one word's list in this shard; {nullptr, nullptr} if the word is not in the shard.
    std::pair<const uint8_t*, const uint8_t*> find(const std::string& word) const;

private:
    std::string file_path;
    std::unique_ptr<MappedFile> file;
    std::vector<int> ids, lengths;
    double length_sum = 0.0;
    uint64_t words = 0, postings_end = 0, dictionary_offset = 0, sparse_start = 0;
    std::vector<std::string> block_first_words;   // the sparse dictionary: one entry per block of 64 words
    std::vector<uint64_t> block_offsets, block_first_lists;
};

// The positions of a word's list read from shards: where each shard's part of the list keeps them.
class ShardPositions : public PositionSource {
public:
    struct Part {
        size_t first;                         // index, in the whole list, of the part's first document
        const uint8_t* positions;             // where the part's positions start
        const uint8_t* end;                   // end of the part's bytes
        std::vector<uint64_t> block_starts;   // byte offset of each block of 128 documents, from positions
        std::shared_ptr<const ShardReader> shard;   // keeps the mapped file alive
    };
    std::vector<Part> parts;

    void decode(const PostingList& list, size_t i, std::vector<int>& out) const override;
};

// Decodes one shard's part of a word's list (the bytes ShardReader::find returned) and appends it to list: its doc
// ids and ends now, and a Part of source for its positions. Throws std::length_error if the list would hold more
// than 2^32 - 1 positions, std::runtime_error if the bytes are corrupt.
void append_shard_list(const std::shared_ptr<const ShardReader>& shard, const uint8_t* begin, const uint8_t* end,
                       PostingList& list, ShardPositions& source);
