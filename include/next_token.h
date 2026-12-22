#pragma once
#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

struct NextTokenExample {
    std::vector<int> input;
    std::vector<int> target;
};

// Non-overlapping input windows with one-token overlap at their boundary.
inline std::vector<NextTokenExample> next_token_examples(const std::vector<int>& tokens, std::size_t context) {
    if (context == 0) throw std::invalid_argument("context must be positive");
    std::vector<NextTokenExample> examples;
    for (std::size_t start = 0; start + 1 < tokens.size();) {
        const auto count = std::min(context, tokens.size() - start - 1);
        examples.push_back({{tokens.begin() + start, tokens.begin() + start + count},
                            {tokens.begin() + start + 1, tokens.begin() + start + count + 1}});
        start += count;
    }
    return examples;
}
