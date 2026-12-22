#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

// A read-only view of one word's positions in one document; empty when the word is not in the document.
struct PositionSpan {
    const int* first = nullptr;
    const int* last = nullptr;

    const int* begin() const { return first; }
    const int* end() const { return last; }
    size_t size() const { return static_cast<size_t>(last - first); }
    bool empty() const { return first == last; }
};

struct PostingList;

// Where the positions of a list read from disk stay until they are needed (shard.hpp). Decoding them all would not
// fit in memory for the common words of MS MARCO V2.1 ("the" has about a billion positions).
struct PositionSource {
    virtual ~PositionSource() = default;
    // The positions of the list's i-th document, increasing.
    virtual void decode(const PostingList& list, size_t i, std::vector<int>& out) const = 0;
};

// The documents that contain one word and the word's positions in each, in three flat arrays: about 8 bytes per
// document plus 4 per position (one object per document, each with its own array of positions, took about 50 bytes
// more per document, which did not fit MS MARCO's 8.8 million passages in memory).
struct PostingList {
    std::vector<int> doc_ids;        // increasing
    std::vector<uint32_t> ends;      // the positions in doc_ids[i] are positions[start(i) .. ends[i])
    std::vector<int> positions;      // word numbers inside the document, increasing within each document

    // A list read from disk has no positions array: each document's positions are decoded from source when first
    // asked for, and kept in decoded.
    std::shared_ptr<const PositionSource> source;
    mutable std::unordered_map<size_t, std::vector<int>> decoded;

    size_t start(size_t i) const { return i == 0 ? 0 : ends[i - 1]; }
    int frequency(size_t i) const { return static_cast<int>(ends[i] - start(i)); }

    // The positions in the i-th document.
    PositionSpan span(size_t i) const {
        if (!source) {
            const int* base = positions.data();
            return {base + start(i), base + ends[i]};
        }
        auto it = decoded.find(i);
        if (it == decoded.end()) {
            std::vector<int> found;
            source->decode(*this, i, found);
            it = decoded.emplace(i, std::move(found)).first;
        }
        const int* base = it->second.data();
        return {base, base + it->second.size()};
    }
};
