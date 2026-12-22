#pragma once
#include <cstddef>
#include <limits>
#include <vector>
#include <string>
#include "inverted_index.hpp"
#include "tokenizer.hpp"

struct SearchResult {
    int doc_id;
    double score;
};

// BM25 of a parsed query in each matched document: the sum of the scores of its leaves (words and phrases); a NOT
// counts only its first part.
//
// For MS MARCO V2.1 (113.5 million segments, where B2's (+ ...) of every word of a question matches nearly all of
// them) the query is prepared once (each leaf's words, list and idf), each word's list is walked alongside the
// matched documents instead of searched for every document, and only the top k are kept. The formulas and the order
// of the additions are the ones of the per-document version (score_words, score_node), so every score is the same
// to the last bit.
class BM25Scorer {
private:
    const InvertedIndex& index;
    Tokenizer tokenizer;

    double k1;
    double b;

    struct Leaf {
        std::vector<std::string> words;
        const PostingList* list = nullptr;   // a one-word leaf's list (nullptr: the word is in no document)
        double idf = 0.0;
        size_t at = 0;                       // where the walk is in list->doc_ids
    };
    struct Node {
        QueryOperator op;
        int leaf = -1;                       // TERM and PHRASE: index in the leaves
        std::vector<Node> children;          // AND, OR; NOT keeps only its first part
    };

    // The per-document version: score of one word or phrase, and of a whole parsed query, in one document.
    double score_words(const std::vector<std::string>& words, int doc_id, int N, double avgdl) const;
    double score_node(const QueryNode& node, int doc_id, int N, double avgdl) const;

    Node prepare(const QueryNode& node, std::vector<Leaf>& leaves, int N) const;
    static double add_up(const Node& node, const std::vector<double>& leaf_scores);

public:
    BM25Scorer(const InvertedIndex& idx, double k1_val = 1.2, double b_val = 0.75);

    // The matched documents (from index.search) by score, higher first, ties by lower doc id; only the first k.
    std::vector<SearchResult> score(const std::vector<int>& matched_docs, const std::string& query,
                                    size_t k = std::numeric_limits<size_t>::max()) const;
    // The same, one document at a time as before (kept to check that score gives the same numbers).
    std::vector<SearchResult> score_per_document(const std::vector<int>& matched_docs, const std::string& query) const;
};
