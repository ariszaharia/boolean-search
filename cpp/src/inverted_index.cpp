#include "inverted_index.hpp"
#include "shard.hpp"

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
    if (!shards.empty()) throw std::logic_error("InvertedIndex::add_document: an index opened from shards is read-only");
    if (has_documents && doc_id <= last_doc_id) {
        throw std::invalid_argument("InvertedIndex::add_document: doc_id must be strictly increasing (got " +
                                    std::to_string(doc_id) + " after " + std::to_string(last_doc_id) + ")");
    }
    last_doc_id = doc_id;
    has_documents = true;

    std::vector<std::string> tokens = tokenizer.tokenize(text);
    std::unordered_map<std::string, std::vector<int>> word_positions;
    for (int pos = 0; pos < static_cast<int>(tokens.size()); ++pos) {
        word_positions[tokens[pos]].push_back(pos);
    }
    // Documents arrive in increasing id order, so every word's list stays sorted by doc id.
    for (const auto& [word, positions] : word_positions) {
        PostingList& list = index[word];
        list.doc_ids.push_back(doc_id);
        list.positions.insert(list.positions.end(), positions.begin(), positions.end());
        if (list.positions.size() > UINT32_MAX) {
            throw std::length_error("InvertedIndex::add_document: too many positions for the word '" + word + "'");
        }
        list.ends.push_back(static_cast<uint32_t>(list.positions.size()));
    }
    doc_ids.push_back(doc_id);
    doc_lengths.push_back(static_cast<int>(tokens.size()));
    total_length += tokens.size();
    total_docs++;
}

int InvertedIndex::load_tsv(const std::string& path) {
    // Binary mode: in text mode, Windows ends the file at the first Ctrl-Z byte (0x1A), which some MS MARCO V2.1
    // segments contain, and the rest of the corpus was silently dropped. The '\r' of a Windows line end is removed
    // below, so SciFact reads the same either way.
    std::ifstream in(path, std::ios::binary);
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
    // The arrays grew by doubling; give back the unused room (up to half of each array on a large corpus).
    for (auto& [word, list] : index) {
        list.doc_ids.shrink_to_fit();
        list.ends.shrink_to_fit();
        list.positions.shrink_to_fit();
    }
    doc_ids.shrink_to_fit();
    doc_lengths.shrink_to_fit();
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
    trim_shard_lists();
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
    const PostingList* list = list_of(word);
    return list ? list->doc_ids : std::vector<int>();
}

namespace {
// Whether the words occur one after another: word i at position start + i, for some start. With count_all, how many
// such starts there are; otherwise 1 at the first one found.
int phrase_matches(const std::vector<PositionSpan>& words, bool count_all) {
    int count = 0;
    for (int start : words[0]) {
        bool all_found = true;
        for (size_t i = 1; i < words.size() && all_found; ++i) {
            all_found = std::binary_search(words[i].begin(), words[i].end(), start + static_cast<int>(i));
        }
        if (all_found) {
            count++;
            if (!count_all) break;
        }
    }
    return count;
}
}  // namespace

std::vector<int> InvertedIndex::evaluate_phrase(const std::vector<std::string>& tokens) const {
    if (tokens.empty()) return {};
    std::vector<const PostingList*> lists;
    for (const std::string& token : tokens) {
        const PostingList* list = list_of(token);
        if (!list) return {};
        lists.push_back(list);
    }
    // The documents that contain every word, found by walking the shortest list; the positions are then read only
    // for those documents (a common word's positions, e.g. "of" in MS MARCO, are never read in full).
    size_t shortest = 0;
    for (size_t k = 1; k < lists.size(); ++k) {
        if (lists[k]->doc_ids.size() < lists[shortest]->doc_ids.size()) shortest = k;
    }
    std::vector<int> result;
    std::vector<size_t> at(lists.size(), 0);   // where the current document is in each list
    std::vector<PositionSpan> words(lists.size());
    for (size_t d = 0; d < lists[shortest]->doc_ids.size(); ++d) {
        const int doc = lists[shortest]->doc_ids[d];
        bool in_all = true;
        for (size_t k = 0; k < lists.size() && in_all; ++k) {
            if (k == shortest) {
                at[k] = d;
                continue;
            }
            const std::vector<int>& docs = lists[k]->doc_ids;
            at[k] = static_cast<size_t>(std::lower_bound(docs.begin() + at[k], docs.end(), doc) - docs.begin());
            if (at[k] == docs.size()) return result;   // this word occurs in no later document
            in_all = docs[at[k]] == doc;
        }
        if (!in_all) continue;
        for (size_t k = 0; k < lists.size(); ++k) words[k] = lists[k]->span(at[k]);
        if (phrase_matches(words, false) > 0) result.push_back(doc);
    }
    return result;
}


// ===== Statistics =====

std::pair<const PostingList*, size_t> InvertedIndex::find_posting(const std::string& token, int doc_id) const {
    const PostingList* list = list_of(token);
    if (!list) return {nullptr, 0};
    const std::vector<int>& docs = list->doc_ids;   // sorted, so a binary search is enough
    auto p = std::lower_bound(docs.begin(), docs.end(), doc_id);
    if (p == docs.end() || *p != doc_id) return {nullptr, 0};
    return {list, static_cast<size_t>(p - docs.begin())};
}

PositionSpan InvertedIndex::positions(const std::string& token, int doc_id) const {
    auto [list, i] = find_posting(token, doc_id);
    if (!list) return {};
    return list->span(i);
}

int InvertedIndex::get_term_frequency(const std::string& term, int doc_id) const {
    auto [list, i] = find_posting(term, doc_id);
    return list ? list->frequency(i) : 0;
}

int InvertedIndex::get_doc_frequency(const std::string& term) const {
    const PostingList* list = list_of(term);
    return list ? static_cast<int>(list->doc_ids.size()) : 0;
}

int InvertedIndex::phrase_frequency(const std::vector<std::string>& tokens, int doc_id) const {
    if (tokens.empty()) return 0;
    std::vector<PositionSpan> word_positions;
    for (const std::string& token : tokens) {
        PositionSpan p = positions(token, doc_id);
        if (p.empty()) return 0;
        word_positions.push_back(p);
    }
    // The phrase starts at every position of the first word where word i appears exactly i positions later.
    return phrase_matches(word_positions, true);
}

int InvertedIndex::get_total_docs() const { return total_docs; }

double InvertedIndex::get_avg_doc_length() const {
    return total_docs == 0 ? 0.0 : total_length / total_docs;
}

long long InvertedIndex::doc_index(int doc_id) const {
    if (dense_ids) {
        const long long i = static_cast<long long>(doc_id) - first_id;
        return (i >= 0 && i < static_cast<long long>(doc_lengths.size())) ? i : -1;
    }
    auto p = std::lower_bound(doc_ids.begin(), doc_ids.end(), doc_id);
    return (p != doc_ids.end() && *p == doc_id) ? static_cast<long long>(p - doc_ids.begin()) : -1;
}

int InvertedIndex::get_doc_length(int doc_id) const {
    const long long i = doc_index(doc_id);
    return i < 0 ? 0 : doc_lengths[static_cast<size_t>(i)];
}

bool InvertedIndex::has_document(int doc_id) const { return doc_index(doc_id) >= 0; }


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
    trim_shard_lists();
    QueryNode ast = parse(query);
    if (!has_document(doc_id)) {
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
// Format (version 4): version, total_docs, total_length, the documents (id and length), then every word with its
// three arrays (doc ids, ends, positions). Every list starts with its length. Version 3 also held the texts.

namespace {
constexpr uint32_t INDEX_FORMAT_VERSION = 4;

// An array: its length, then its values.
template <typename T>
void write_array(std::ofstream& out, const std::vector<T>& values) {
    const size_t n = values.size();
    out.write(reinterpret_cast<const char*>(&n), sizeof(n));
    if (n > 0) out.write(reinterpret_cast<const char*>(values.data()), n * sizeof(T));
}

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

template <typename T>
void read_array(std::ifstream& in, std::uintmax_t file_size, std::vector<T>& values) {
    values.resize(read_count(in, file_size));
    if (!values.empty()) in.read(reinterpret_cast<char*>(values.data()), values.size() * sizeof(T));
}
}  // namespace

void InvertedIndex::save(const std::string& path) const {
    if (!shards.empty()) throw std::logic_error("InvertedIndex::save: an index opened from shards cannot be saved");
    std::ofstream out(path, std::ios::binary);
    if (!out.is_open()) throw std::runtime_error("File open");

    write_value(out, INDEX_FORMAT_VERSION);
    write_value(out, total_docs);
    write_value(out, total_length);
    write_array(out, doc_ids);
    write_array(out, doc_lengths);

    write_value(out, index.size());
    for (const auto& [word, list] : index) {
        write_text(out, word);
        write_array(out, list.doc_ids);
        write_array(out, list.ends);
        write_array(out, list.positions);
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
        read_array(in, file_size, doc_ids);
        read_array(in, file_size, doc_lengths);
        if (doc_lengths.size() != doc_ids.size()) throw_truncated();

        size_t n_words = read_count(in, file_size);
        for (size_t i = 0; i < n_words; i++) {
            std::string word = read_text(in, file_size);
            PostingList& list = index[word];
            read_array(in, file_size, list.doc_ids);
            read_array(in, file_size, list.ends);
            read_array(in, file_size, list.positions);
            if (!in) throw_truncated();
        }
        if (!in) throw_truncated();
    } catch (...) {
        *this = InvertedIndex();
        throw;
    }

    // add_document after a load must still continue after the highest loaded id.
    has_documents = !doc_ids.empty();
    last_doc_id = has_documents ? doc_ids.back() : 0;
}


// ===== Shards =====

void InvertedIndex::save_shard(const std::string& path) const {
    if (!shards.empty()) throw std::logic_error("InvertedIndex::save_shard: the index is already in shards");
    std::vector<const std::string*> words;
    words.reserve(index.size());
    for (const auto& entry : index) words.push_back(&entry.first);
    std::sort(words.begin(), words.end(), [](const std::string* a, const std::string* b) { return *a < *b; });
    ShardWriter writer(path);
    for (const std::string* word : words) writer.add_word(*word, index.at(*word));
    writer.finish(doc_ids, doc_lengths, total_length);
}

void InvertedIndex::open_shards(const std::vector<std::string>& paths) {
    InvertedIndex opened;
    for (const std::string& path : paths) {
        auto shard = std::make_shared<const ShardReader>(path);
        const std::vector<int>& ids = shard->doc_ids();
        if (!ids.empty() && !opened.doc_ids.empty() && ids.front() <= opened.doc_ids.back()) {
            throw std::runtime_error("index shards: " + path + " does not follow the previous shard's documents");
        }
        opened.doc_ids.insert(opened.doc_ids.end(), ids.begin(), ids.end());
        opened.doc_lengths.insert(opened.doc_lengths.end(), shard->doc_lengths().begin(), shard->doc_lengths().end());
        opened.total_length += shard->total_length();   // sums of whole numbers, exact as in a single index
        opened.shards.push_back(std::move(shard));
    }
    if (opened.shards.empty()) throw std::runtime_error("InvertedIndex::open_shards: no shards");
    opened.total_docs = static_cast<int>(opened.doc_ids.size());
    opened.has_documents = !opened.doc_ids.empty();
    opened.last_doc_id = opened.has_documents ? opened.doc_ids.back() : 0;
    // Consecutive ids (MS MARCO's) need no array: 450 MB less for V2.1.
    if (opened.has_documents &&
        static_cast<long long>(opened.doc_ids.back()) - opened.doc_ids.front() + 1 ==
            static_cast<long long>(opened.doc_ids.size())) {
        opened.dense_ids = true;
        opened.first_id = opened.doc_ids.front();
        opened.doc_ids = std::vector<int>();
    }
    opened.doc_lengths.shrink_to_fit();
    *this = std::move(opened);
}

std::vector<std::string> InvertedIndex::shard_files(const std::string& folder) {
    std::vector<std::string> files;
    for (const auto& entry : std::filesystem::directory_iterator(folder)) {
        const std::string name = entry.path().filename().string();
        if (entry.is_regular_file() && name.rfind("shard_", 0) == 0 && entry.path().extension() == ".lxs") {
            files.push_back(entry.path().string());
        }
    }
    std::sort(files.begin(), files.end());
    return files;
}

int InvertedIndex::load_corpus(const std::string& path) {
    std::error_code error;
    if (std::filesystem::is_directory(path, error)) {
        open_shards(shard_files(path));
        return total_docs;
    }
    return load_tsv(path);
}

const PostingList* InvertedIndex::list_of(const std::string& word) const {
    if (shards.empty()) {
        auto it = index.find(word);
        return it == index.end() ? nullptr : &it->second;
    }
    auto it = shard_lists.find(word);
    if (it == shard_lists.end()) {
        PostingList list;
        auto source = std::make_shared<ShardPositions>();
        for (const auto& shard : shards) {
            auto [begin, end] = shard->find(word);
            if (begin) append_shard_list(shard, begin, end, list, *source);
        }
        if (!list.doc_ids.empty()) list.source = std::move(source);
        it = shard_lists.emplace(word, std::move(list)).first;
    }
    return it->second.doc_ids.empty() ? nullptr : &it->second;
}

void InvertedIndex::trim_shard_lists() const {
    constexpr size_t LIMIT = size_t(2) << 30;   // 2 GB of lists read from shards
    size_t bytes = 0;
    for (const auto& [word, list] : shard_lists) {
        bytes += word.size() + 4 * (list.doc_ids.capacity() + list.ends.capacity()) + 64 * list.decoded.size();
        for (const auto& [i, positions] : list.decoded) bytes += 4 * positions.capacity();
    }
    if (bytes > LIMIT) shard_lists.clear();
}
