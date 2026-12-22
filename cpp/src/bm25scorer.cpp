#include "bm25scorer.hpp"
#include <cmath>
#include <algorithm>

BM25Scorer::BM25Scorer(const InvertedIndex& idx, double k1_val, double b_val)
    : index(idx), k1(k1_val), b(b_val) {}


// ===== One document at a time (the original version, kept as the reference) =====

double BM25Scorer::score_words(const std::vector<std::string>& words, int doc_id, int N, double avgdl) const {
    if (words.empty()) return 0.0;

    int tf = (words.size() == 1) ? index.get_term_frequency(words[0], doc_id)
                                 : index.phrase_frequency(words, doc_id);
    if (tf == 0) return 0.0;

    double idf = 0.0;
    for (const std::string& word : words) {
        int n_qi = index.get_doc_frequency(word);
        idf += std::log(1.0 + (N - n_qi + 0.5) / (n_qi + 0.5));
    }

    int doc_length = index.get_doc_length(doc_id);
    double numerator = tf * (k1 + 1.0);
    double denominator = tf + k1 * (1.0 - b + b * (static_cast<double>(doc_length) / avgdl));

    return idf * (numerator / denominator);
}

double BM25Scorer::score_node(const QueryNode& node, int doc_id, int N, double avgdl) const {
    if (node.op == QueryOperator::TERM || node.op == QueryOperator::PHRASE) {
        return score_words(tokenizer.tokenize(node.term), doc_id, N, avgdl);
    }
    if (node.op == QueryOperator::NOT) {
        if (node.children.empty()) return 0.0;
        return score_node(node.children[0], doc_id, N, avgdl);
    }
    double total = 0.0;
    for (const QueryNode& child : node.children) {
        total += score_node(child, doc_id, N, avgdl);
    }
    return total;
}

namespace {
// Higher score first, ties by lower doc id: a total order, so the top k are the first k of the full sort.
bool ranks_before(const SearchResult& a, const SearchResult& b) {
    if (a.score != b.score) return a.score > b.score;
    return a.doc_id < b.doc_id;
}

// The first position at or after `from` whose doc id is at least doc (galloping: cheap when the documents asked
// for are close together, as when nearly every document matched, and when they are far apart).
size_t advance(const std::vector<int>& ids, size_t from, int doc) {
    const size_t n = ids.size();
    if (from >= n || ids[from] >= doc) return from;
    size_t low = from, step = 1;   // ids[low] < doc
    while (low + step < n && ids[low + step] < doc) {
        low += step;
        step *= 2;
    }
    const size_t high = std::min(low + step, n);
    return static_cast<size_t>(std::lower_bound(ids.begin() + low + 1, ids.begin() + high, doc) - ids.begin());
}
}  // namespace

std::vector<SearchResult> BM25Scorer::score_per_document(const std::vector<int>& matched_docs,
                                                         const std::string& query) const {
    std::vector<SearchResult> results;
    if (matched_docs.empty()) return results;
    int N = index.get_total_docs();
    if (N == 0) return results;
    double avgdl = index.get_avg_doc_length();
    QueryNode ast = index.parse(query);
    results.reserve(matched_docs.size());
    for (int doc_id : matched_docs) results.push_back({doc_id, score_node(ast, doc_id, N, avgdl)});
    std::sort(results.begin(), results.end(), ranks_before);
    return results;
}


// ===== The whole matched set at once =====

BM25Scorer::Node BM25Scorer::prepare(const QueryNode& node, std::vector<Leaf>& leaves, int N) const {
    Node prepared{node.op, -1, {}};
    if (node.op == QueryOperator::TERM || node.op == QueryOperator::PHRASE) {
        Leaf leaf;
        leaf.words = tokenizer.tokenize(node.term);
        // As in score_words: the idf of a phrase is the sum of its words' idfs, added in the same order.
        for (const std::string& word : leaf.words) {
            int n_qi = index.get_doc_frequency(word);
            leaf.idf += std::log(1.0 + (N - n_qi + 0.5) / (n_qi + 0.5));
        }
        if (leaf.words.size() == 1) leaf.list = index.postings(leaf.words[0]);
        prepared.leaf = static_cast<int>(leaves.size());
        leaves.push_back(std::move(leaf));
        return prepared;
    }
    if (node.op == QueryOperator::NOT) {
        if (!node.children.empty()) prepared.children.push_back(prepare(node.children[0], leaves, N));
        return prepared;
    }
    for (const QueryNode& child : node.children) prepared.children.push_back(prepare(child, leaves, N));
    return prepared;
}

double BM25Scorer::add_up(const Node& node, const std::vector<double>& leaf_scores) {
    if (node.leaf >= 0) return leaf_scores[static_cast<size_t>(node.leaf)];
    if (node.op == QueryOperator::NOT) return node.children.empty() ? 0.0 : add_up(node.children[0], leaf_scores);
    double total = 0.0;
    for (const Node& child : node.children) total += add_up(child, leaf_scores);
    return total;
}

std::vector<SearchResult> BM25Scorer::score(const std::vector<int>& matched_docs, const std::string& query,
                                            size_t k) const {
    std::vector<SearchResult> results;
    if (matched_docs.empty() || k == 0) return results;
    const int N = index.get_total_docs();
    if (N == 0) return results;
    const double avgdl = index.get_avg_doc_length();

    std::vector<Leaf> leaves;
    const Node root = prepare(index.parse(query), leaves, N);
    std::vector<double> leaf_scores(leaves.size(), 0.0);
    // The walk along each list needs increasing documents (search returns them so); otherwise each document is
    // searched for from the start of the list.
    const bool increasing = std::is_sorted(matched_docs.begin(), matched_docs.end());

    // The best k so far, as a heap whose top is the worst of them.
    auto worse_on_top = [](const SearchResult& a, const SearchResult& b) { return ranks_before(a, b); };
    const bool keep_all = k >= matched_docs.size();
    results.reserve(keep_all ? matched_docs.size() : k);

    for (int doc_id : matched_docs) {
        double length_part = 0.0;
        bool have_length = false;
        for (size_t i = 0; i < leaves.size(); ++i) {
            Leaf& leaf = leaves[i];
            int tf = 0;
            if (leaf.words.size() == 1) {
                if (leaf.list) {
                    const std::vector<int>& ids = leaf.list->doc_ids;
                    leaf.at = advance(ids, increasing ? leaf.at : 0, doc_id);
                    if (leaf.at < ids.size() && ids[leaf.at] == doc_id) tf = leaf.list->frequency(leaf.at);
                }
            } else if (!leaf.words.empty()) {
                tf = index.phrase_frequency(leaf.words, doc_id);
            }
            if (tf == 0) {
                leaf_scores[i] = 0.0;
                continue;
            }
            if (!have_length) {
                // The same expression as score_words: k1 * (1 - b + b * length / avgdl), then added to tf.
                length_part = k1 * (1.0 - b + b * (static_cast<double>(index.get_doc_length(doc_id)) / avgdl));
                have_length = true;
            }
            double numerator = tf * (k1 + 1.0);
            double denominator = tf + length_part;
            leaf_scores[i] = leaf.idf * (numerator / denominator);
        }
        const SearchResult result{doc_id, add_up(root, leaf_scores)};
        if (keep_all || results.size() < k) {
            results.push_back(result);
            if (!keep_all && results.size() == k) std::make_heap(results.begin(), results.end(), worse_on_top);
        } else if (ranks_before(result, results.front())) {
            std::pop_heap(results.begin(), results.end(), worse_on_top);
            results.back() = result;
            std::push_heap(results.begin(), results.end(), worse_on_top);
        }
    }
    std::sort(results.begin(), results.end(), ranks_before);
    return results;
}
