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
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot read corpus: " + path.string());
    std::set<std::string> unique;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.find_first_not_of(" \t") != std::string::npos) unique.insert(line);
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
        if (argc < 4 || argc > 6) throw std::invalid_argument("Usage: prepare_training CORPUS.txt OUTPUT_DIR MERGES [VALIDATION.txt [TOKENIZER_DOCUMENT_LIMIT]]");
        auto docs = read_documents(argv[1]);
        std::mt19937 rng(42);
        std::vector<std::string> train, val;
        if (argc >= 5) {
            val = read_documents(argv[4]);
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
        int merges = std::stoi(argv[3]); if (merges < 0 || merges > 30000) throw std::invalid_argument("Invalid merge count");
        auto tokenizer_docs = train;
        if (argc == 6) {
            int limit = std::stoi(argv[5]);
            if (limit < 1) throw std::invalid_argument("Tokenizer document limit must be positive");
            if (tokenizer_docs.size() > static_cast<size_t>(limit)) tokenizer_docs.resize(static_cast<size_t>(limit));
        }
        BPETokenizer tokenizer(32000); tokenizer.train(tokenizer_docs, merges);
        fs::path output(argv[2]); fs::create_directories(output);
        tokenizer.save((output/"tokenizer.bin").string());
        write_tokens(output/"train_tokens.bin",train,tokenizer);
        write_tokens(output/"validation_tokens.bin",val,tokenizer);
        std::ofstream meta(output/"metadata.json");
        meta << "{\"vocab_size\":" << tokenizer.vocab_size() << ",\"train_documents\":" << train.size() << ",\"validation_documents\":" << val.size() << ",\"tokenizer_documents\":" << tokenizer_docs.size() << ",\"split\":\"" << (argc >= 5 ? "provided" : "random") << "\",\"seed\":42,\"token_format\":\"uint32 little-endian\"}\n";
        if (!meta) throw std::runtime_error("Cannot write metadata");
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
