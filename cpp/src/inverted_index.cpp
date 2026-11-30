#include "inverted_index.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace {
// isspace on a negative char (a UTF-8 byte) is undefined, so convert to unsigned first.
bool is_space(char c) { return std::isspace(static_cast<unsigned char>(c)) != 0; }
}  // namespace


// ===== Building the index =====

void InvertedIndex::add_document(int doc_id, const std::string& text) {
    if (has_documents && doc_id <= last_doc_id) {
        throw std::invalid_argument("InvertedIndex::add_document: doc_id must be strictly increasing (got " +
                                    std::to_string(doc_id) + " after " + std::to_string(last_doc_id) + ")");
    }
    last_doc_id = doc_id;
    has_documents = true;
    documents[doc_id] = text;

    std::vector<std::string> tokens = tokenizer.tokenize(text);
    std::unordered_map<std::string, std::vector<int>> word_positions;
    for (int pos = 0; pos < static_cast<int>(tokens.size()); ++pos) {
        word_positions[tokens[pos]].push_back(pos);
    }
    // Documents arrive in increasing id order, so every posting list stays sorted by doc id.
    for (const auto& [word, positions] : word_positions) {
        index[word].push_back({doc_id, static_cast<int>(positions.size()), positions});
    }
    doc_lengths[doc_id] = static_cast<int>(tokens.size());
    total_length += tokens.size();
    total_docs++;
}

int InvertedIndex::load_tsv(const std::string& path) {
    std::ifstream in(path);
    if (!in) return -1;
    std::string line;
    int loaded = 0;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        size_t tab = line.find('\t');
        if (tab == std::string::npos) continue;
        add_document(std::stoi(line.substr(0, tab)), line.substr(tab + 1));
        loaded++;
    }
    return loaded;
}


// ===== Operations on sorted lists of document ids =====

std::vector<int> InvertedIndex::unite(const std::vector<int>& a, const std::vector<int>& b) const {
    std::vector<int> result;
    result.reserve(a.size() + b.size());
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) {
            result.push_back(a[i]);
            i++;
            j++;
        } else if (a[i] < b[j]) {
            result.push_back(a[i++]);
        } else {
            result.push_back(b[j++]);
        }
    }
    while (i < a.size()) result.push_back(a[i++]);
    while (j < b.size()) result.push_back(b[j++]);
    return result;
}

std::vector<int> InvertedIndex::intersect(const std::vector<int>& a, const std::vector<int>& b) const {
    std::vector<int> result;
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) {
            result.push_back(a[i]);
            i++;
            j++;
        } else if (a[i] < b[j]) {
            i++;
        } else {
            j++;
        }
    }
    return result;
}

std::vector<int> InvertedIndex::difference(const std::vector<int>& a, const std::vector<int>& b) const {
    std::vector<int> result;
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) {
            i++;
            j++;
        } else if (a[i] < b[j]) {
            result.push_back(a[i++]);
        } else {
            j++;
        }
    }
    while (i < a.size()) result.push_back(a[i++]);
    return result;
}


// ===== Parsing a query =====

QueryNode InvertedIndex::parse_query(const std::string& query, size_t& pos, int depth) const {
    while (pos < query.length() && is_space(query[pos])) pos++;
    if (pos >= query.length()) throw ParseError("unexpected end of query", pos);

    // An operator: ( op operand operand ... )
    if (query[pos] == '(') {
        if (depth >= 500) throw ParseError("query nested too deeply", pos);
        size_t open_pos = pos;
        pos++;
        while (pos < query.length() && is_space(query[pos])) pos++;
        if (pos >= query.length()) throw ParseError("expected an operator after '('", pos);

        QueryOperator op;
        if (query[pos] == '^') op = QueryOperator::AND;
        else if (query[pos] == '+') op = QueryOperator::OR;
        else if (query[pos] == '-') op = QueryOperator::NOT;
        else throw ParseError("expected operator ^, + or - after '('", pos);
        pos++;

        QueryNode node(op);
        while (true) {
            while (pos < query.length() && is_space(query[pos])) pos++;
            if (pos >= query.length()) throw ParseError("missing ')' for the '(' opened", open_pos);
            if (query[pos] == ')') {
                pos++;
                break;
            }
            node.children.push_back(parse_query(query, pos, depth + 1));
        }
        if (node.children.empty()) throw ParseError("operator with no operands", open_pos);
        // (- A) would return A itself, the opposite of what it seems to say: there is no "everything except".
        if (op == QueryOperator::NOT && node.children.size() < 2)
            throw ParseError("'-' needs at least two operands: (- A B) keeps A without B", open_pos);
        return node;
    }

    if (query[pos] == ')') throw ParseError("unexpected ')'", pos);

    // A phrase: "words between quotes"
    if (query[pos] == '"') {
        size_t open_pos = pos;
        pos++;
        size_t start = pos;
        while (pos < query.length() && query[pos] != '"') pos++;
        if (pos >= query.length()) throw ParseError("unterminated quote", open_pos);
        std::string phrase = query.substr(start, pos - start);
        pos++;
        if (tokenizer.tokenize(phrase).empty()) throw ParseError("empty phrase", open_pos);
        return QueryNode(QueryOperator::PHRASE, phrase);
    }

    // A word: everything up to the next space or ')'
    size_t start = pos;
    while (pos < query.length() && !is_space(query[pos]) && query[pos] != ')') {
        // foo"bar" or a(b would otherwise be read as one term; reject them instead.
        if (query[pos] == '(' || query[pos] == '"')
            throw ParseError("'(' or '\"' inside a term (a space is missing before it)", pos);
        pos++;
    }
    std::string term = query.substr(start, pos - start);
    if (tokenizer.tokenize(term).empty()) throw ParseError("term has no searchable characters", start);
    return QueryNode(QueryOperator::TERM, term);
}

QueryNode InvertedIndex::parse(const std::string& query) const {
    size_t pos = 0;
    QueryNode ast = parse_query(query, pos);
    while (pos < query.length() && is_space(query[pos])) pos++;
    if (pos < query.length()) throw ParseError("unexpected text after the query", pos);
    return ast;
}


// ===== Evaluating a query =====

std::vector<int> InvertedIndex::search(const std::string& query) const {
    return evaluate_ast(parse(query));
}

std::vector<int> InvertedIndex::evaluate_ast(const QueryNode& node) const {
    if (node.op == QueryOperator::TERM) {
        // A term the tokenizer splits into several words (T-cell) is searched as a phrase.
        std::vector<std::string> tokens = tokenizer.tokenize(node.term);
        return tokens.size() == 1 ? documents_with_word(tokens[0]) : evaluate_phrase(tokens);
    }
    if (node.op == QueryOperator::PHRASE) return evaluate_phrase(tokenizer.tokenize(node.term));
    if (node.children.empty()) return {};

    // AND, OR, NOT: the first operand's documents, combined with each further operand in turn.
    std::vector<int> result = evaluate_ast(node.children[0]);
    for (size_t i = 1; i < node.children.size(); i++) {
        if (node.op == QueryOperator::OR) {
            result = unite(result, evaluate_ast(node.children[i]));
            continue;
        }
        if (result.empty()) break;   // AND and NOT cannot grow an empty result
        if (node.op == QueryOperator::AND) result = intersect(result, evaluate_ast(node.children[i]));
        else result = difference(result, evaluate_ast(node.children[i]));
    }
    return result;
}

std::vector<int> InvertedIndex::documents_with_word(const std::string& word) const {
    auto it = index.find(word);
    if (it == index.end()) return {};
    std::vector<int> doc_ids;
    doc_ids.reserve(it->second.size());
    for (const Posting& p : it->second) doc_ids.push_back(p.doc_id);
    return doc_ids;
}

std::vector<int> InvertedIndex::evaluate_phrase(const std::vector<std::string>& tokens) const {
    if (tokens.empty()) return {};
    auto first = index.find(tokens[0]);
    if (first == index.end()) return {};

    // For each candidate document, the positions where the phrase so far ends.
    std::unordered_map<int, std::vector<int>> candidates;
    for (const Posting& p : first->second) candidates[p.doc_id] = p.positions;

    for (size_t i = 1; i < tokens.size(); ++i) {
        auto next = index.find(tokens[i]);
        if (next == index.end()) return {};
        std::unordered_map<int, std::vector<int>> still_matching;
        for (const Posting& p : next->second) {
            auto candidate = candidates.find(p.doc_id);
            if (candidate == candidates.end()) continue;
            // The positions of word i that come right after an end of the phrase so far.
            const std::vector<int>& ends = candidate->second;
            std::vector<int> new_ends;
            size_t e = 0, n = 0;
            while (e < ends.size() && n < p.positions.size()) {
                if (ends[e] + 1 == p.positions[n]) {
                    new_ends.push_back(p.positions[n]);
                    e++;
                    n++;
                } else if (ends[e] + 1 < p.positions[n]) {
                    e++;
                } else {
                    n++;
                }
            }
            if (!new_ends.empty()) still_matching[p.doc_id] = new_ends;
        }
        candidates = std::move(still_matching);
        if (candidates.empty()) return {};
    }

    std::vector<int> result;
    result.reserve(candidates.size());
    for (const auto& pair : candidates) result.push_back(pair.first);
    std::sort(result.begin(), result.end());
    return result;
}


// ===== Statistics =====

const Posting* InvertedIndex::find_posting(const std::string& token, int doc_id) const {
    auto it = index.find(token);
    if (it == index.end()) return nullptr;
    const std::vector<Posting>& postings = it->second;   // sorted by doc_id, so a binary search is enough
    auto p = std::lower_bound(postings.begin(), postings.end(), doc_id,
                              [](const Posting& x, int id) { return x.doc_id < id; });
    return (p != postings.end() && p->doc_id == doc_id) ? &*p : nullptr;
}

const std::vector<int>* InvertedIndex::positions(const std::string& token, int doc_id) const {
    const Posting* p = find_posting(token, doc_id);
    return p ? &p->positions : nullptr;
}

int InvertedIndex::get_term_frequency(const std::string& term, int doc_id) const {
    const Posting* p = find_posting(term, doc_id);
    return p ? p->frequency : 0;
}

int InvertedIndex::get_doc_frequency(const std::string& term) const {
    auto it = index.find(term);
    return it == index.end() ? 0 : static_cast<int>(it->second.size());
}

int InvertedIndex::phrase_frequency(const std::vector<std::string>& tokens, int doc_id) const {
    if (tokens.empty()) return 0;
    std::vector<const std::vector<int>*> word_positions;
    for (const std::string& token : tokens) {
        const std::vector<int>* p = positions(token, doc_id);
        if (!p) return 0;
        word_positions.push_back(p);
    }
    // The phrase starts at every position of the first word where word i appears exactly i positions later.
    int count = 0;
    for (int start : *word_positions[0]) {
        bool all_found = true;
        for (size_t i = 1; i < word_positions.size() && all_found; ++i) {
            all_found = std::binary_search(word_positions[i]->begin(), word_positions[i]->end(),
                                           start + static_cast<int>(i));
        }
        if (all_found) count++;
    }
    return count;
}

const std::string& InvertedIndex::get_document(int doc_id) const {
    auto it = documents.find(doc_id);
    if (it == documents.end()) {
        throw std::out_of_range("InvertedIndex::get_document: no document with id " + std::to_string(doc_id));
    }
    return it->second;
}

int InvertedIndex::get_total_docs() const { return total_docs; }

double InvertedIndex::get_avg_doc_length() const {
    return total_docs == 0 ? 0.0 : total_length / total_docs;
}

int InvertedIndex::get_doc_length(int doc_id) const {
    auto it = doc_lengths.find(doc_id);
    return it == doc_lengths.end() ? 0 : it->second;
}


// ===== why-not =====
// explain_node follows evaluate_ast exactly, but for one document: every part of the query is checked (no early
// exit), so the explanation shows all of them, not only the first that failed.

namespace {
std::string times(int n) { return std::to_string(n) + (n == 1 ? " time" : " times"); }
std::string documents_count(int n) { return std::to_string(n) + (n == 1 ? " document" : " documents"); }

void render_into(const Explanation& e, int depth, std::string& out) {
    out += std::string(2 * depth, ' ') + (e.holds ? "[yes] " : "[no]  ") + e.part + "  --  " + e.reason + "\n";
    for (const Explanation& child : e.children) render_into(child, depth + 1, out);
}
}  // namespace

Explanation InvertedIndex::explain(const std::string& query, int doc_id) const {
    QueryNode ast = parse(query);
    if (documents.find(doc_id) == documents.end()) {
        throw std::out_of_range("InvertedIndex::explain: no document with id " + std::to_string(doc_id));
    }
    return explain_node(ast, doc_id);
}

std::string InvertedIndex::render(const Explanation& explanation) {
    std::string out;
    render_into(explanation, 0, out);
    return out;
}

Explanation InvertedIndex::explain_phrase(const std::string& part, const std::vector<std::string>& tokens,
                                          int doc_id) const {
    Explanation e;
    e.part = part;
    int found = phrase_frequency(tokens, doc_id);
    e.holds = found > 0;

    // How often each word of the phrase occurs in the document on its own, e.g. "vitamin 3x, d 0x".
    std::string words;
    bool every_word = true;
    for (const std::string& token : tokens) {
        int tf = get_term_frequency(token, doc_id);
        if (tf == 0) every_word = false;
        words += (words.empty() ? "" : ", ") + token + " " + std::to_string(tf) + "x";
    }

    if (e.holds) e.reason = "the phrase occurs " + times(found) + " in the document";
    else if (every_word) e.reason = "every word occurs, but never next to each other in this order (" + words + ")";
    else e.reason = "a word of the phrase is not in the document (" + words + ")";
    int corpus = static_cast<int>(evaluate_phrase(tokens).size());
    e.reason += "; the phrase is in " + documents_count(corpus) + " of the corpus";
    return e;
}

Explanation InvertedIndex::explain_node(const QueryNode& node, int doc_id) const {
    if (node.op == QueryOperator::TERM) {
        std::vector<std::string> tokens = tokenizer.tokenize(node.term);
        if (tokens.size() != 1) {
            // As in evaluate_ast: a term the tokenizer splits into several words (T-cell) is searched as a phrase.
            std::string as_phrase;
            for (const std::string& token : tokens) as_phrase += (as_phrase.empty() ? "" : " ") + token;
            Explanation e = explain_phrase(node.term, tokens, doc_id);
            e.reason = "searched as the phrase \"" + as_phrase + "\": " + e.reason;
            return e;
        }
        Explanation e;
        e.part = node.term;
        int tf = get_term_frequency(tokens[0], doc_id);
        int df = get_doc_frequency(tokens[0]);
        e.holds = tf > 0;
        if (e.holds) e.reason = "occurs " + times(tf) + " in the document";
        else if (df == 0) e.reason = "not in the document, and not in any document of the corpus";
        else e.reason = "not in the document (it is in " + documents_count(df) + " of the corpus)";
        return e;
    }
    if (node.op == QueryOperator::PHRASE) {
        return explain_phrase("\"" + node.term + "\"", tokenizer.tokenize(node.term), doc_id);
    }

    Explanation e;
    int held = 0;
    for (const QueryNode& child : node.children) {
        e.children.push_back(explain_node(child, doc_id));
        if (e.children.back().holds) held++;
    }
    const int n = static_cast<int>(node.children.size());
    const std::string counts = std::to_string(held) + " of " + std::to_string(n) + " hold";

    if (node.op == QueryOperator::AND) {
        e.part = "(^ ... " + std::to_string(n) + " parts)";
        e.holds = (held == n);
        e.reason = "every part must hold; " + counts;
    } else if (node.op == QueryOperator::OR) {
        e.part = "(+ ... " + std::to_string(n) + " parts)";
        e.holds = (held > 0);
        e.reason = "at least one part must hold; " + counts;
    } else {
        // (- A B C ...): A, without the documents of B, C, ... (as difference() in evaluate_ast).
        e.part = "(- ... " + std::to_string(n) + " parts)";
        const bool kept = e.children[0].holds;
        std::string excluded_by;
        for (int i = 1; i < n; i++) {
            if (e.children[i].holds) excluded_by += (excluded_by.empty() ? "" : ", ") + e.children[i].part;
        }
        e.holds = kept && excluded_by.empty();
        if (!kept) e.reason = "the first part (the one kept) does not hold";
        else if (!excluded_by.empty()) e.reason = "the first part holds, but the document is excluded by: " + excluded_by;
        else e.reason = "the first part holds and none of the excluded parts does";
        e.children[0].part = "keep: " + e.children[0].part;
        for (int i = 1; i < n; i++) e.children[i].part = "without: " + e.children[i].part;
    }
    return e;
}


// ===== On disk =====
// Format (version 3): version, total_docs, total_length, the document lengths, the postings of every word, the
// document texts. Every list starts with its length.

namespace {
constexpr uint32_t INDEX_FORMAT_VERSION = 3;

template <typename T>
void write_value(std::ofstream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

void write_text(std::ofstream& out, const std::string& text) {
    write_value(out, text.size());
    out.write(text.data(), text.size());
}

template <typename T>
void read_value(std::ifstream& in, T& value) {
    in.read(reinterpret_cast<char*>(&value), sizeof(value));
}

[[noreturn]] void throw_truncated() {
    throw std::runtime_error("InvertedIndex::load: file ended too early (truncated or corrupt index)");
}

// Reads one count (a length or a number of items). Every item takes at least one byte, so a count bigger than the
// bytes left in the file means the file is bad. Checking it before allocating avoids reserving gigabytes for a
// garbage number.
size_t read_count(std::ifstream& in, std::uintmax_t file_size) {
    size_t n = 0;
    read_value(in, n);
    if (!in) throw_truncated();
    std::uintmax_t position = static_cast<std::uintmax_t>(in.tellg());
    if (n > file_size - position) throw_truncated();
    return n;
}

std::string read_text(std::ifstream& in, std::uintmax_t file_size) {
    std::string text(read_count(in, file_size), '\0');
    if (!text.empty()) in.read(&text[0], text.size());
    return text;
}
}  // namespace

void InvertedIndex::save(const std::string& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out.is_open()) throw std::runtime_error("File open");

    write_value(out, INDEX_FORMAT_VERSION);
    write_value(out, total_docs);
    write_value(out, total_length);

    write_value(out, doc_lengths.size());
    for (const auto& [doc_id, length] : doc_lengths) {
        write_value(out, doc_id);
        write_value(out, length);
    }

    write_value(out, index.size());
    for (const auto& [word, postings] : index) {
        write_text(out, word);
        write_value(out, postings.size());
        for (const Posting& posting : postings) {
            write_value(out, posting.doc_id);
            write_value(out, posting.frequency);
            write_value(out, posting.positions.size());
            if (!posting.positions.empty()) {
                out.write(reinterpret_cast<const char*>(posting.positions.data()),
                          posting.positions.size() * sizeof(int));
            }
        }
    }

    write_value(out, documents.size());
    for (const auto& [doc_id, text] : documents) {
        write_value(out, doc_id);
        write_text(out, text);
    }
}

void InvertedIndex::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) throw std::runtime_error("Could not open file for reading");

    uint32_t format_version = 0;
    read_value(in, format_version);
    if (format_version != INDEX_FORMAT_VERSION) {
        throw std::runtime_error("InvertedIndex::load: unsupported index format version " +
                                 std::to_string(format_version) + " (expected " +
                                 std::to_string(INDEX_FORMAT_VERSION) + "). Rebuild the index.");
    }

    // Loading replaces whatever this index held before. If the file turns out to be bad, the index is left empty
    // rather than half loaded.
    *this = InvertedIndex();
    try {
        const std::uintmax_t file_size = std::filesystem::file_size(path);
        read_value(in, total_docs);
        read_value(in, total_length);

        size_t n_lengths = read_count(in, file_size);
        for (size_t i = 0; i < n_lengths; i++) {
            int doc_id, length;
            read_value(in, doc_id);
            read_value(in, length);
            doc_lengths[doc_id] = length;
        }

        size_t n_words = read_count(in, file_size);
        for (size_t i = 0; i < n_words; i++) {
            std::string word = read_text(in, file_size);
            size_t n_postings = read_count(in, file_size);
            std::vector<Posting> postings;
            postings.reserve(n_postings);
            for (size_t j = 0; j < n_postings; j++) {
                Posting p;
                read_value(in, p.doc_id);
                read_value(in, p.frequency);
                p.positions.resize(read_count(in, file_size));
                if (!p.positions.empty()) {
                    in.read(reinterpret_cast<char*>(p.positions.data()), p.positions.size() * sizeof(int));
                }
                postings.push_back(p);
            }
            index[word] = postings;
        }

        size_t n_documents = read_count(in, file_size);
        for (size_t i = 0; i < n_documents; i++) {
            int doc_id;
            read_value(in, doc_id);
            documents[doc_id] = read_text(in, file_size);
        }

        if (!in) throw_truncated();
    } catch (...) {
        *this = InvertedIndex();
        throw;
    }

    // add_document after a load must still continue after the highest loaded id.
    has_documents = !doc_lengths.empty();
    last_doc_id = 0;
    for (const auto& [doc_id, length] : doc_lengths) last_doc_id = std::max(last_doc_id, doc_id);
}
