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
        if (argc != 4) throw std::invalid_argument("Usage: prepare_training CORPUS.txt OUTPUT_DIR MERGES");
        std::ifstream in(argv[1]); if (!in) throw std::runtime_error("Cannot read corpus");
        std::set<std::string> unique;
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.find_first_not_of(" \t") != std::string::npos) unique.insert(line);
        }
        std::vector<std::string> docs(unique.begin(), unique.end());
        if (docs.size() < 10) throw std::runtime_error("Need at least 10 unique documents for a validation split");
        std::mt19937 rng(42); std::shuffle(docs.begin(), docs.end(), rng);
        size_t split = docs.size() - std::max<size_t>(1, docs.size()/10);
        std::vector<std::string> train(docs.begin(), docs.begin()+split), val(docs.begin()+split,docs.end());
        int merges = std::stoi(argv[3]); if (merges < 0 || merges > 30000) throw std::invalid_argument("Invalid merge count");
        BPETokenizer tokenizer(32000); tokenizer.train(train, merges);
        fs::path output(argv[2]); fs::create_directories(output);
        tokenizer.save((output/"tokenizer.bin").string());
        write_tokens(output/"train_tokens.bin",train,tokenizer);
        write_tokens(output/"validation_tokens.bin",val,tokenizer);
        std::ofstream meta(output/"metadata.json");
        meta << "{\"vocab_size\":" << tokenizer.vocab_size() << ",\"train_documents\":" << train.size() << ",\"validation_documents\":" << val.size() << ",\"seed\":42,\"token_format\":\"uint32 little-endian\"}\n";
        if (!meta) throw std::runtime_error("Cannot write metadata");
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
