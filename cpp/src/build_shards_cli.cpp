// Builds an index in shards, for a corpus too big for memory (MS MARCO V2.1). The other programs then take the
// folder in place of the corpus TSV and read the index from disk (inverted_index.hpp, shard.hpp).
//
// Usage: build_shards_cli <corpus.tsv | -> <folder> [documents per shard = 4000000] [first shard = 0]
//   corpus.tsv   one document per line: id <TAB> text (ids increasing); "-" reads the lines from standard input
//   folder       gets shard_0000.lxs, shard_0001.lxs, ...
//   first shard  to continue a build that was stopped: the number of the first shard to write, when the folder
//                already holds exactly the shards before it (the input must then start with that shard's documents)
// Each shard is built in memory (about 1.5 GB per million MS MARCO V2.1 segments) and then written to disk, first
// under a temporary name: a shard_*.lxs file is always complete.
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include "inverted_index.hpp"
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace {
std::string shard_name(const std::string& folder, int number) {
    char name[32];
    std::snprintf(name, sizeof(name), "shard_%04d.lxs", number);
    return (std::filesystem::path(folder) / name).string();
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: build_shards_cli <corpus.tsv | -> <folder> [documents per shard] [first shard]\n";
        return 1;
    }
    const std::string corpus = argv[1];
    const std::string folder = argv[2];
    const long long per_shard = (argc > 3) ? std::stoll(argv[3]) : 4000000;
    const int first_shard = (argc > 4) ? std::stoi(argv[4]) : 0;
    if (per_shard <= 0 || first_shard < 0) { std::cerr << "bad documents per shard or first shard\n"; return 1; }

    std::filesystem::create_directories(folder);
    const std::vector<std::string> existing = InvertedIndex::shard_files(folder);
    bool continues = static_cast<int>(existing.size()) == first_shard;
    for (int i = 0; continues && i < first_shard; ++i) continues = existing[i] == shard_name(folder, i);
    if (!continues) {
        std::cerr << folder << " holds " << existing.size() << " shards; expected exactly shards 0 to "
                  << first_shard - 1 << "\n";
        return 1;
    }

    // Binary mode: in text mode Windows ends the input at a Ctrl-Z byte (see load_tsv).
    std::ifstream file;
    std::istream* in = &std::cin;
    if (corpus == "-") {
#ifdef _WIN32
        _setmode(_fileno(stdin), _O_BINARY);
#endif
        std::ios::sync_with_stdio(false);
    } else {
        file.open(corpus, std::ios::binary);
        if (!file) { std::cerr << "Cannot open " << corpus << "\n"; return 1; }
        in = &file;
    }

    const auto started = std::chrono::steady_clock::now();
    auto seconds = [&] {
        return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - started).count();
    };
    InvertedIndex index;
    long long in_shard = 0, total = 0;
    int shards = first_shard;
    auto write_shard = [&] {
        const std::string path = shard_name(folder, shards);
        index.save_shard(path + ".part");
        std::filesystem::rename(path + ".part", path);
        std::cerr << "shard " << shards << ": " << in_shard << " documents, "
                  << std::filesystem::file_size(path) / (1 << 20) << " MB (" << total << " in all, " << seconds()
                  << " s)\n";
        shards++;
        in_shard = 0;
        index = InvertedIndex();
    };

    std::string line;
    while (std::getline(*in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const size_t tab = line.find('\t');
        if (tab == std::string::npos) continue;
        index.add_document(std::stoi(line.substr(0, tab)), line.substr(tab + 1));
        in_shard++;
        total++;
        if (in_shard == per_shard) write_shard();
    }
    if (in_shard > 0) write_shard();
    std::cerr << "Done: " << total << " documents in shards " << first_shard << " to " << shards - 1 << ", "
              << seconds() << " s\n";
    return 0;
}
