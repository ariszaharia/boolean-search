// Tests for an index written in shards and read back from disk (shard.hpp): it must answer everything exactly as
// the same index in memory. Each test prints PASS or FAIL; the program exits with 1 if any fail.
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include "bm25scorer.hpp"
#include "inverted_index.hpp"
#include "ssr_scorer.hpp"

static int failures = 0;

static void report(const std::string& name, bool ok) {
    if (!ok) failures++;
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << name << "\n";
}

namespace fs = std::filesystem;

// Documents of random words from a small vocabulary, so that common words have lists longer than one block of
// positions (128 documents) and repeat inside documents.
static std::vector<std::pair<int, std::string>> make_corpus(int n, bool gaps) {
    const std::vector<std::string> words = {"the", "of", "cell", "cells", "stem", "immune", "response", "t",
                                            "mutation", "a", "b", "c", "rare1", "rare2", "zeta"};
    std::mt19937 random(20261222);
    std::vector<std::pair<int, std::string>> docs;
    int id = 3;
    for (int d = 0; d < n; ++d) {
        id += gaps ? 1 + static_cast<int>(random() % 5) : 1;
        std::string text;
        const int length = 1 + static_cast<int>(random() % 40);
        for (int w = 0; w < length; ++w) {
            size_t pick = random() % 12;            // rare1, rare2, zeta appear only by the rule below
            if (d % 97 == 0 && w == 0) pick = 12;
            if (d % 151 == 0 && w == 1) pick = 13;
            text += (w ? " " : "") + words[pick];
        }
        if (d % 50 == 0) text += " T-cell stem-cells";
        docs.push_back({id, text});
    }
    return docs;
}

// Writes the corpus as shards of the given sizes, in a new folder (Windows cannot delete a shard that an index still
// has open); returns their paths.
static std::vector<std::string> write_shards(const std::vector<std::pair<int, std::string>>& docs,
                                             const std::vector<size_t>& sizes, std::string& folder) {
    static int written = 0;
    folder = (fs::temp_directory_path() / "licenta_test_shards" / std::to_string(written++)).string();
    fs::create_directories(folder);
    std::vector<std::string> paths;
    size_t next = 0;
    for (size_t s = 0; s < sizes.size(); ++s) {
        InvertedIndex part;
        for (size_t i = 0; i < sizes[s]; ++i, ++next) part.add_document(docs[next].first, docs[next].second);
        paths.push_back((fs::path(folder) / ("shard_000" + std::to_string(s) + ".lxs")).string());
        part.save_shard(paths.back());
    }
    return paths;
}

static bool same_everywhere(const InvertedIndex& a, const InvertedIndex& b,
                            const std::vector<std::pair<int, std::string>>& docs) {
    const std::vector<std::string> queries = {
        "the", "of", "cell", "rare1", "rare2", "zeta", "missing", "T-cell", "\"stem cells\"", "\"the of\"",
        "\"of of\"", "\"the the the\"", "\"cell missing\"", "(^ stem immune)", "(+ rare1 rare2 zeta)",
        "(- the of)", "(- (+ a b) c \"t cell\")", "(^ \"immune response\" (+ mutation cells))", "stem-cells"};
    BM25Scorer bm25_a(a), bm25_b(b);
    SSRScorer ssr_a(a), ssr_b(b);
    for (const std::string& q : queries) {
        std::vector<int> found = a.search(q);
        if (found != b.search(q)) { std::cout << "  search differs: " << q << "\n"; return false; }
        auto sa = bm25_a.score(found, q), sb = bm25_b.score(found, q);
        auto ta = ssr_a.score(found, q), tb = ssr_b.score(found, q);
        if (sa.size() != sb.size() || ta.size() != tb.size()) return false;
        for (size_t i = 0; i < sa.size(); ++i) {
            if (sa[i].doc_id != sb[i].doc_id || sa[i].score != sb[i].score) {
                std::cout << "  BM25 differs: " << q << "\n";
                return false;
            }
            if (ta[i].doc_id != tb[i].doc_id || ta[i].score != tb[i].score) {
                std::cout << "  SSR differs: " << q << "\n";
                return false;
            }
        }
        for (size_t d = 0; d < docs.size(); d += 37) {
            if (InvertedIndex::render(a.explain(q, docs[d].first)) != InvertedIndex::render(b.explain(q, docs[d].first))) {
                std::cout << "  why-not differs: " << q << "\n";
                return false;
            }
        }
    }
    if (a.get_total_docs() != b.get_total_docs() || a.get_avg_doc_length() != b.get_avg_doc_length()) return false;
    for (const auto& [id, text] : docs) {
        if (a.get_doc_length(id) != b.get_doc_length(id)) return false;
        for (const std::string& w : a.tokenize(text)) {
            PositionSpan pa = a.positions(w, id), pb = b.positions(w, id);
            if (std::vector<int>(pa.begin(), pa.end()) != std::vector<int>(pb.begin(), pb.end())) {
                std::cout << "  positions differ: " << w << " in " << id << "\n";
                return false;
            }
            if (a.get_doc_frequency(w) != b.get_doc_frequency(w)) return false;
        }
    }
    // Ids that are not documents.
    return a.get_doc_length(docs.back().first + 1) == b.get_doc_length(docs.back().first + 1) &&
           b.get_doc_length(0) == 0 && b.positions("the", 0).empty();
}

int main() {
    const fs::path all = fs::temp_directory_path() / "licenta_test_shards";
    fs::remove_all(all);
    std::string folder;

    for (bool gaps : {false, true}) {
        const auto docs = make_corpus(1000, gaps);
        InvertedIndex memory;
        for (const auto& [id, text] : docs) memory.add_document(id, text);
        const std::string kind = gaps ? " (ids with gaps)" : " (consecutive ids)";

        InvertedIndex one;
        one.open_shards(write_shards(docs, {1000}, folder));
        report("one shard answers as the index in memory" + kind, same_everywhere(memory, one, docs));

        InvertedIndex three;
        three.open_shards(write_shards(docs, {1, 600, 399}, folder));
        report("three shards answer as the index in memory" + kind, same_everywhere(memory, three, docs));
        report("load_corpus opens a folder of shards" + kind, [&] {
            InvertedIndex opened;
            return opened.load_corpus(folder) == 1000 && same_everywhere(memory, opened, docs);
        }());
    }

    const auto docs = make_corpus(300, true);
    const std::vector<std::string> paths = write_shards(docs, {100, 200}, folder);
    {
        InvertedIndex ix;
        ix.open_shards(paths);
        bool threw = false;
        try { ix.add_document(100000, "new"); } catch (const std::logic_error&) { threw = true; }
        report("an index opened from shards cannot be changed", threw);
    }
    {
        InvertedIndex ix;
        bool threw = false;
        try { ix.open_shards({paths[1], paths[0]}); } catch (const std::runtime_error&) { threw = true; }
        report("shards out of order are rejected", threw);
    }
    {
        // A shard cut short must be refused, not read past its end.
        const std::string cut = (fs::path(folder) / "cut.lxs").string();
        fs::copy_file(paths[0], cut);
        fs::resize_file(cut, fs::file_size(cut) - 20);
        InvertedIndex ix;
        bool threw = false;
        try { ix.open_shards({cut}); } catch (const std::runtime_error&) { threw = true; }
        report("a truncated shard is rejected", threw);
    }
    {
        InvertedIndex ix;
        bool threw = false;
        try { ix.open_shards({(fs::path(folder) / "none.lxs").string()}); } catch (const std::runtime_error&) { threw = true; }
        report("a missing shard is reported", threw);
    }

    fs::remove_all(all);
    std::cout << (failures == 0 ? "All shard tests passed\n" : "Some shard tests FAILED\n");
    return failures == 0 ? 0 : 1;
}
