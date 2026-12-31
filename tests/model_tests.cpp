#include "mini_transformer.h"
#include "next_token.h"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <random>
#include <set>
#include <algorithm>

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

// Exhaustive finite differences on two tiny layers, two heads, and repeated embeddings.
struct ModelTestAccess {
    static void verify_gradients() {
        TransformerConfig c;
        c.vocab_size = 7; c.embedding_dim = 4; c.num_layers = 2; c.num_heads = 2;
        c.ff_dim = 6; c.max_seq_length = 4;
        MiniTransformer model(c);
        std::mt19937 rng(123);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        for (auto& p : model.parameter_rows()) for (float& v : *p.values)
            v = dist(rng) + (p.name.find("gamma") != std::string::npos ? 1.0f : 0.0f);
        std::vector<int> input{2, 4, 4, 5}, targets{4, 4, 5, 3};
        float loss = model.reference_gradients(input, targets);
        check(std::abs(loss - model.calculate_sequence_loss(input, targets)) < 1e-5f, "training/evaluation loss parity");
        auto grads = model.get_gradients();
        std::set<std::string> groups, nonzero;
        size_t count = 0;
        double worst = 0;
        constexpr float eps = 0.001f;
        for (auto& p : model.parameter_rows()) {
            groups.insert(p.name);
            for (size_t j = 0; j < p.values->size(); ++j) {
                float& value = (*p.values)[j]; float saved = value;
                value = saved + eps; float plus = model.calculate_sequence_loss(input, targets);
                value = saved - eps; float minus = model.calculate_sequence_loss(input, targets);
                value = saved;
                float numeric = (plus - minus) / (2 * eps), analytic = grads.at(p.name).at(p.row).at(j);
                double error = std::abs(numeric - analytic);
                worst = std::max(worst, error);
                if (std::abs(analytic) > 1e-6f) nonzero.insert(p.name);
                if (!std::isfinite(analytic) || error > 0.001 + 0.015 * std::max(std::abs(numeric), std::abs(analytic))) {
                    std::cerr << "Gradient mismatch: " << p.name << '[' << p.row << ',' << j << "] numerical=" << numeric << " analytic=" << analytic << '\n';
                    throw std::runtime_error("Finite difference failed");
                }
                ++count;
            }
        }
        check(groups == nonzero, "Every parameter group must receive a gradient");
        std::cout << "Verified " << count << " parameters across " << groups.size() << " groups; max absolute error " << worst << '\n';
        const auto before = model.weights_.token_embeddings[4];
        model.apply_reference_gradients(0.01f);
        check(model.weights_.token_embeddings[4] != before, "Embedding must update");
    }
};

int main() {
    try {
        ModelTestAccess::verify_gradients();
        auto windows = next_token_examples({1, 2, 3, 4, 5, 6}, 2);
        check(windows.size() == 3, "window count");
        check(windows[0].input == std::vector<int>({1, 2}), "shifted input");
        check(windows[0].target == std::vector<int>({2, 3}), "shifted target");
        check(windows[1].input.front() == 3 && windows[2].target.back() == 6, "boundary coverage");
        check(next_token_examples({1}, 2).empty(), "short sequence");
        BPETokenizer tokenizer(300);
        tokenizer.train({"hello world", "hello world", "hello world", "hello\nworld", "hello\nworld"}, 15);
        check(tokenizer.decode(tokenizer.encode("hello world")) == "hello world", "tokenizer roundtrip");
        check(tokenizer.encode("hello world").size() == 2, "BPE uses leading-space word boundaries");
        check(tokenizer.encode("hello\nworld").size() == 3, "BPE keeps newline separate");
        tokenizer.save("test_tokenizer.bin");
        BPETokenizer loaded;
        loaded.load("test_tokenizer.bin");
        check(loaded.encode("hello world") == tokenizer.encode("hello world"), "tokenizer checkpoint");
        TransformerConfig c;
        c.vocab_size = 8; c.embedding_dim = 8; c.num_layers = 1; c.num_heads = 2;
        c.ff_dim = 16; c.max_seq_length = 8;
        MiniTransformer model(c);
        auto ex = next_token_examples({2, 4, 5, 6, 3}, 8).front();
        float before = model.calculate_sequence_loss(ex.input, ex.target);
        for (int i = 0; i < 100; ++i) model.training_step(ex.input, ex.target, 0.05f);
        float after = model.calculate_sequence_loss(ex.input, ex.target);
        std::cout << "Next-token loss: " << before << " -> " << after << '\n';
        check(std::isfinite(before) && std::isfinite(after) && after < before, "training must reduce next-token loss");
        model.save("test_model.bin");
        MiniTransformer restored(c);
        restored.load("test_model.bin");
        check(std::abs(restored.calculate_sequence_loss(ex.input, ex.target) - after) < 1e-5f, "model checkpoint roundtrip");
        auto prefix = model.test_forward({2, 4});
        auto longer = model.test_forward({2, 4, 5});
        for (std::size_t i = 0; i < prefix.size(); ++i)
            for (std::size_t j = 0; j < prefix[i].size(); ++j)
                check(std::abs(prefix[i][j] - longer[i][j]) < 1e-4f, "causal masking");
        std::cout << "Model tests passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
