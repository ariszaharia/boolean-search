#pragma once
// The engine's index: for every word, the documents that contain it and the positions where it occurs. It answers
// Boolean queries (search), explains why a document is or is not in a query's result (explain), and is saved to and
// loaded from disk (save, load). It keeps no document texts (nothing in the engine reads them; the Python side
// reads data/scifact.tsv itself), only each document's length.
//
// A corpus too big for memory (MS MARCO V2.1) is built in shards (save_shard, one run of documents at a time) and
// then opened in place (open_shards): only the documents' lengths stay in memory, and a word's list is read from the
// shards when a query first needs it (shard.hpp). Every query, score and explanation is the same as with the whole
// index in memory.
//
// Query language (prefix notation):
//   (^ A B ...)   AND: documents that contain all of A, B, ...
//   (+ A B ...)   OR: documents that contain at least one of A, B, ...
//   (- A B ...)   NOT: documents of A that are in none of B, ...  (at least two operands)
//   "a b c"       a phrase: the words one after another
//   word          one word (a word the tokenizer splits, like T-cell, is searched as a phrase)

#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "tokenizer.hpp"
#include "types.hpp"

class ShardReader;

class ParseError : public std::runtime_error {
public:
    size_t position;
    ParseError(const std::string& msg, size_t pos)
        : std::runtime_error(msg + " (at position " + std::to_string(pos) + ")"), position(pos) {}
};

enum class QueryOperator { AND, OR, TERM, PHRASE, NOT };

struct QueryNode {
    QueryOperator op;
    std::string term;                   // the word or the phrase (TERM, PHRASE)
    std::vector<QueryNode> children;    // the operands (AND, OR, NOT)

    QueryNode(QueryOperator o) : op(o) {}
    QueryNode(QueryOperator o, const std::string& t) : op(o), term(t) {}
};

// why-not: one part of a query, whether one document satisfies it, and the evidence.
// The children are the parts inside an operator, in the order they were written.
struct Explanation {
    std::string part;      // the part of the query, e.g.  tb   "vitamin d"   (^ ... 3 parts)
    bool holds = false;    // true = the document satisfies this part
    std::string reason;    // the evidence, e.g. "occurs 4 times in the document"
    std::vector<Explanation> children;
};

class InvertedIndex {
public:
    // --- Building ---
    // Adds one document; ids must be strictly increasing.
    void add_document(int doc_id, const std::string& text);
    // Adds every line "id <TAB> text" of a file (ids increasing). Returns how many, or -1 if the file cannot be read.
    int load_tsv(const std::string& path);
    // A corpus for the programs: a folder of shards (opened with open_shards) or a TSV file (load_tsv). Returns how
    // many documents, or -1 if it cannot be read.
    int load_corpus(const std::string& path);

    // --- Queries ---
    // The ids (increasing) of the documents that match the query. Throws ParseError for a bad query.
    std::vector<int> search(const std::string& query) const;
    // Parses a query into its syntax tree (throws ParseError). The scorers use it.
    QueryNode parse(const std::string& query) const;
    // Splits text into the engine's tokens (lowercase, alphanumeric runs), as queries and documents are split.
    std::vector<std::string> tokenize(const std::string& text) const { return tokenizer.tokenize(text); }

    // --- why-not ---
    // Evaluates the query for one document only, and records for every part of the query whether the document
    // satisfies it and why. The top's holds is true exactly when search(query) contains the document. Throws
    // ParseError for a bad query, std::out_of_range for a document not in the index.
    Explanation explain(const std::string& query, int doc_id) const;
    // The explanation as indented text, one line per part:  [yes] or [no], the part, the evidence.
    static std::string render(const Explanation& explanation);

    // --- Statistics (for BM25 and SSR) ---
    int get_total_docs() const;
    double get_avg_doc_length() const;
    int get_doc_length(int doc_id) const;
    int get_doc_frequency(const std::string& term) const;                // how many documents contain the word
    int get_term_frequency(const std::string& term, int doc_id) const;   // how often a document contains it
    // How many times the words occur one after another in a document.
    int phrase_frequency(const std::vector<std::string>& tokens, int doc_id) const;
    // The positions (word numbers, from 0) of one token in one document; empty if it does not occur there.
    PositionSpan positions(const std::string& token, int doc_id) const;
    // A word's whole list (documents, frequencies, positions), or nullptr if no document contains it. Valid until
    // the next search or explain (lists read from shards may then be dropped).
    const PostingList* postings(const std::string& word) const { return list_of(word); }

    // --- On disk ---
    void save(const std::string& path) const;
    void load(const std::string& path);
    // Writes the index as one shard (shard.hpp).
    void save_shard(const std::string& path) const;
    // Opens shards written by save_shard, in the order of their documents, and replaces what the index held. The
    // index then cannot be changed (add_document, save, save_shard throw std::logic_error).
    void open_shards(const std::vector<std::string>& paths);
    // The shard files of a folder (shard_*.lxs), in order.
    static std::vector<std::string> shard_files(const std::string& folder);

private:
    std::unordered_map<std::string, PostingList> index;   // word -> its documents and positions
    std::vector<int> doc_ids;                              // every document, increasing
    std::vector<int> doc_lengths;                          // in words, doc_lengths[i] of doc_ids[i]
    double total_length = 0.0;                                      // sum of all document lengths
    int total_docs = 0;
    int last_doc_id = 0;
    bool has_documents = false;
    Tokenizer tokenizer;

    // Opened from shards: the shards, and the lists read from them so far (an empty list for a word in none).
    std::vector<std::shared_ptr<const ShardReader>> shards;
    mutable std::unordered_map<std::string, PostingList> shard_lists;
    bool dense_ids = false;      // the documents are first_id, first_id + 1, ... (doc_ids is then left empty)
    int first_id = 0;

    // A word's list, or nullptr if no document contains it.
    const PostingList* list_of(const std::string& word) const;
    // Forgets the lists read from shards when they take too much memory. Called only when a query starts, since
    // the lists are referred to by pointer while one runs.
    void trim_shard_lists() const;
    // Where a document is in doc_ids / doc_lengths, or -1.
    long long doc_index(int doc_id) const;

    QueryNode parse_query(const std::string& query, size_t& pos, int depth = 0) const;
    std::vector<int> evaluate_ast(const QueryNode& node) const;
    std::vector<int> documents_with_word(const std::string& word) const;
    std::vector<int> evaluate_phrase(const std::vector<std::string>& tokens) const;
    // Where one document is in a word's list: the word's list and the document's place in it (list null if the word
    // is not in the document).
    std::pair<const PostingList*, size_t> find_posting(const std::string& token, int doc_id) const;
    bool has_document(int doc_id) const;
    Explanation explain_node(const QueryNode& node, int doc_id) const;
    Explanation explain_phrase(const std::string& part, const std::vector<std::string>& tokens, int doc_id) const;

    // Operations on sorted lists of document ids.
    std::vector<int> unite(const std::vector<int>& a, const std::vector<int>& b) const;
    std::vector<int> intersect(const std::vector<int>& a, const std::vector<int>& b) const;
    std::vector<int> difference(const std::vector<int>& a, const std::vector<int>& b) const;
};
