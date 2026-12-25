#include "mini_transformer.h"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc < 3) return 1;
    try {
        std::ifstream in(argv[1], std::ios::binary);
        int header[7]{};
        if (!in.read(reinterpret_cast<char*>(header), sizeof(header)) || (header[0] != -3 && header[0] != -4))
            throw std::runtime_error("Invalid header");
        TransformerConfig c;
        c.vocab_size=header[1]; c.embedding_dim=header[2]; c.num_layers=header[3]; c.num_heads=header[4]; c.ff_dim=header[5]; c.max_seq_length=header[6];
        MiniTransformer model(c); model.load(argv[1]);
        std::vector<int> tokens; for (int i=2; i<argc; ++i) tokens.push_back(std::stoi(argv[i]));
        auto logits = model.test_forward(tokens);
        std::cout << std::setprecision(9);
        for (const auto& row : logits) { for (float z : row) std::cout << z << ' '; std::cout << '\n'; }
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
