#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

// The documents that contain one word and the word's positions in each, in three flat arrays: about 8 bytes per
// document plus 4 per position (one object per document, each with its own array of positions, took about 50 bytes
// more per document, which did not fit MS MARCO's 8.8 million passages in memory).
struct PostingList {
    std::vector<int> doc_ids;        // increasing
    std::vector<uint32_t> ends;      // the positions in doc_ids[i] are positions[start(i) .. ends[i])
    std::vector<int> positions;      // word numbers inside the document, increasing within each document

    size_t start(size_t i) const { return i == 0 ? 0 : ends[i - 1]; }
    int frequency(size_t i) const { return static_cast<int>(ends[i] - start(i)); }
};

// A read-only view of one word's positions in one document; empty when the word is not in the document.
struct PositionSpan {
    const int* first = nullptr;
    const int* last = nullptr;

    const int* begin() const { return first; }
    const int* end() const { return last; }
    size_t size() const { return static_cast<size_t>(last - first); }
    bool empty() const { return first == last; }
};
