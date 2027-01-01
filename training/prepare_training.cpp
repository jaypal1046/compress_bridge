#include "bpe_tokenizer.h"
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

std::vector<std::string> read_documents(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot read corpus: " + path.string());
    std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const char delim = (raw.find('\x1e') != std::string::npos) ? '\x1e' : '\n';
    std::set<std::string> unique;
    std::size_t start = 0;
    while (start <= raw.size()) {
        std::size_t end = raw.find(delim, start);
        if (end == std::string::npos) end = raw.size();
        std::string doc = raw.substr(start, end - start);
        if (!doc.empty() && doc.back() == '\r') doc.pop_back();
        if (doc.find_first_not_of(" \t\r\n") != std::string::npos) unique.insert(doc);
        if (end == raw.size()) break;
        start = end + 1;
    }
    return {unique.begin(), unique.end()};
}

void write_tokens(const fs::path& path, const std::vector<std::string>& docs, const BPETokenizer& tokenizer) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot write token file");
    size_t count = 0;
    for (const auto& doc : docs) {
        auto tokens = tokenizer.encode(doc);
        tokens.insert(tokens.begin(), tokenizer.get_bos_token()); tokens.push_back(tokenizer.get_eos_token());
        for (int value : tokens) {
            uint32_t id = static_cast<uint32_t>(value);
            out.write(reinterpret_cast<const char*>(&id), sizeof(id));
        }
        count += tokens.size();
    }
    out.close(); if (!out) throw std::runtime_error("Failed to write token file");
    std::cout << path.string() << ": " << count << " tokens, " << docs.size() << " documents\n";
}

int main(int argc, char** argv) {
    try {
        std::vector<std::string> pos;
        std::string load_tokenizer_path;
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--load-tokenizer") {
                if (i + 1 >= argc) throw std::invalid_argument("--load-tokenizer requires a path");
                load_tokenizer_path = argv[++i];
            } else {
                pos.push_back(arg);
            }
        }
        if (pos.size() < 3 || pos.size() > 5)
            throw std::invalid_argument("Usage: prepare_training [--load-tokenizer TOK.bin] CORPUS.txt OUTPUT_DIR MERGES [VALIDATION.txt [TOKENIZER_DOCUMENT_LIMIT]]");
        auto docs = read_documents(pos[0]);
        std::mt19937 rng(42);
        std::vector<std::string> train, val;
        if (pos.size() >= 4) {
            val = read_documents(pos[3]);
            const std::set<std::string> held_out(val.begin(), val.end());
            for (const auto& doc : docs) if (!held_out.count(doc)) train.push_back(doc);
            if (train.size() < 10 || val.empty()) throw std::runtime_error("Need at least 10 non-overlapping training documents and one validation document");
            std::shuffle(train.begin(), train.end(), rng);
        } else {
            if (docs.size() < 10) throw std::runtime_error("Need at least 10 unique documents for a validation split");
            std::shuffle(docs.begin(), docs.end(), rng);
            size_t split = docs.size() - std::max<size_t>(1, docs.size()/10);
            train.assign(docs.begin(), docs.begin()+split);
            val.assign(docs.begin()+split,docs.end());
        }
        int merges = std::stoi(pos[2]); if (merges < 0 || merges > 30000) throw std::invalid_argument("Invalid merge count");
        auto tokenizer_docs = train;
        if (pos.size() == 5) {
            int limit = std::stoi(pos[4]);
            if (limit < 1) throw std::invalid_argument("Tokenizer document limit must be positive");
            if (tokenizer_docs.size() > static_cast<size_t>(limit)) tokenizer_docs.resize(static_cast<size_t>(limit));
        }
        BPETokenizer tokenizer(32000);
        if (!load_tokenizer_path.empty()) {
            tokenizer.load(load_tokenizer_path);
        } else {
            tokenizer.train(tokenizer_docs, merges);
        }
        fs::path output(pos[1]); fs::create_directories(output);
        if (!load_tokenizer_path.empty() && fs::weakly_canonical(load_tokenizer_path) != fs::weakly_canonical(output/"tokenizer.bin")) {
            fs::copy_file(load_tokenizer_path, output/"tokenizer.bin", fs::copy_options::overwrite_existing);
        } else if (load_tokenizer_path.empty()) {
            tokenizer.save((output/"tokenizer.bin").string());
        }
        write_tokens(output/"train_tokens.bin",train,tokenizer);
        write_tokens(output/"validation_tokens.bin",val,tokenizer);
        std::ofstream meta(output/"metadata.json");
        meta << "{\"vocab_size\":" << tokenizer.vocab_size() << ",\"train_documents\":" << train.size() << ",\"validation_documents\":" << val.size() << ",\"tokenizer_documents\":" << (load_tokenizer_path.empty() ? tokenizer_docs.size() : 0) << ",\"reused_tokenizer\":" << (load_tokenizer_path.empty() ? "false" : "true") << ",\"split\":\"" << (pos.size() >= 4 ? "provided" : "random") << "\",\"seed\":42,\"token_format\":\"uint32 little-endian\"}\n";
        if (!meta) throw std::runtime_error("Cannot write metadata");
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
