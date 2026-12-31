#include "bpe_tokenizer.h"
#include <fstream>
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <iostream>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <limits>

namespace {
// Length-prefix the first symbol: whitespace is a valid BPE byte, not a delimiter.
std::string pair_key(const std::string& left, const std::string& right) {
    return std::to_string(left.size()) + ":" + left + right;
}
std::pair<std::string, std::string> split_pair(const std::string& key) {
    auto colon = key.find(':');
    if (colon == std::string::npos) throw std::runtime_error("Invalid BPE pair");
    auto size = std::stoull(key.substr(0, colon));
    if (size == 0 || size >= key.size() - colon - 1) throw std::runtime_error("Invalid BPE pair length");
    return {key.substr(colon + 1, size), key.substr(colon + 1 + size)};
}
constexpr int vocab_format = -2;
}

BPETokenizer::BPETokenizer(int vocab_size)
    : vocab_size_(vocab_size), pad_token_id_(0), unk_token_id_(1),
      bos_token_id_(2), eos_token_id_(3) {

    // Initialize special tokens
    add_token("<PAD>");
    add_token("<UNK>");
    add_token("<BOS>");
    add_token("<EOS>");

    // Add all single bytes as base tokens (256 tokens)
    for (int i = 0; i < 256; i++) {
        std::string byte_token = std::string(1, (char)i);
        add_token(byte_token);
    }
}

void BPETokenizer::add_token(const std::string& token) {
    if (token_to_id_.count(token)) return;
    int id = token_to_id_.size();
    token_to_id_[token] = id;
    id_to_token_[id] = token;
}

std::vector<std::string> BPETokenizer::byte_encode(const std::string& text) const {
    std::vector<std::string> result;
    for (char c : text) {
        result.push_back(std::string(1, c));
    }
    return result;
}

static inline uint64_t pack_pair(int a, int b) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(b));
}

void BPETokenizer::train(const std::vector<std::string>& texts, int num_merges) {
    std::cerr << "[BPE] Training tokenizer on " << texts.size() << " texts (fast indexed mode)...\n";
    cached_merge_count_ = static_cast<size_t>(-1);

    // Flatten all sequences into doubly-linked integer token nodes (sentinel -1 separates docs).
    size_t total_nodes = 0;
    for (const auto& t : texts) total_nodes += t.size();
    std::vector<int> tok;
    std::vector<int> prev_idx;
    std::vector<int> next_idx;
    std::vector<uint8_t> alive;
    tok.reserve(total_nodes);
    prev_idx.reserve(total_nodes);
    next_idx.reserve(total_nodes);
    alive.reserve(total_nodes);

    for (const auto& text : texts) {
        int doc_start = static_cast<int>(tok.size());
        for (size_t i = 0; i < text.size(); ++i) {
            unsigned char byte = static_cast<unsigned char>(text[i]);
            unsigned char prev_byte = i > 0 ? static_cast<unsigned char>(text[i - 1]) : 0;
            // GPT-2/Llama-style leading-space & newline-preserving pre-token boundaries:
            // - A space starts a new token when preceded by a non-space (attaches spaces to word fronts).
            // - Newlines (\n, \r) never merge into adjacent words or spaces.
            bool break_boundary = (i == 0) ||
                                  (byte == ' ' && prev_byte != ' ') ||
                                  (byte == '\n' || byte == '\r') ||
                                  (prev_byte == '\n' || prev_byte == '\r');
            int id = 4 + static_cast<int>(byte);  // base bytes occupy IDs [4..259]
            int idx = static_cast<int>(tok.size());
            tok.push_back(id);
            prev_idx.push_back(break_boundary ? -1 : idx - 1);
            if (!break_boundary) {
                next_idx[idx - 1] = idx;
            }
            next_idx.push_back(-1);
            alive.push_back(1);
        }
        (void)doc_start;
    }

    // Initial adjacent pair counts + occurrence index.
    std::unordered_map<uint64_t, int> counts;
    std::unordered_map<uint64_t, std::vector<int>> positions;
    counts.reserve(std::min<size_t>(total_nodes / 2 + 1024, 500000));
    positions.reserve(std::min<size_t>(total_nodes / 2 + 1024, 500000));
    for (int i = 0; i < static_cast<int>(tok.size()); ++i) {
        int j = next_idx[i];
        if (j != -1) {
            uint64_t key = pack_pair(tok[i], tok[j]);
            counts[key]++;
            positions[key].push_back(i);
        }
    }

    using HeapItem = std::pair<int, uint64_t>;
    std::priority_queue<HeapItem> heap;
    for (const auto& [key, cnt] : counts) {
        if (cnt >= 2) heap.push({cnt, key});
    }

    for (int merge_idx = 0; merge_idx < num_merges && static_cast<int>(token_to_id_.size()) < vocab_size_; ++merge_idx) {
        uint64_t best_key = 0;
        int best_count = 0;
        while (!heap.empty()) {
            auto [cnt, key] = heap.top();
            heap.pop();
            auto it = counts.find(key);
            if (it == counts.end() || it->second != cnt || cnt < 2) continue;
            int a = static_cast<int>(key >> 32);
            int b = static_cast<int>(key & 0xffffffffu);
            auto ita = id_to_token_.find(a);
            auto itb = id_to_token_.find(b);
            if (ita == id_to_token_.end() || itb == id_to_token_.end()) {
                it->second = 0;
                continue;
            }
            const std::string merged = ita->second + itb->second;
            auto existing = token_to_id_.find(merged);
            if (existing != token_to_id_.end() && existing->second < 4) {
                it->second = 0;
                continue;
            }
            best_key = key;
            best_count = cnt;
            break;
        }
        if (best_count < 2) break;

        int a = static_cast<int>(best_key >> 32);
        int b = static_cast<int>(best_key & 0xffffffffu);
        const std::string t1 = id_to_token_[a];
        const std::string t2 = id_to_token_[b];
        const std::string merged = t1 + t2;
        add_token(merged);
        int new_id = token_to_id_[merged];
        merges_.push_back({pair_key(t1, t2), merged, merge_idx});

        // Swap-out occurrence vector so pushing new entries never invalidates iteration.
        auto occ_it = positions.find(best_key);
        if (occ_it == positions.end()) {
            counts[best_key] = 0;
            continue;
        }
        std::vector<int> occ;
        occ.swap(occ_it->second);
        std::vector<uint64_t> dirty_keys;
        auto bump = [&](uint64_t key, int delta, int pos_node = -1) {
            int& c = counts[key];
            c += delta;
            if (pos_node >= 0) positions[key].push_back(pos_node);
            dirty_keys.push_back(key);
        };

        for (int i : occ) {
            if (!alive[i]) continue;
            int j = next_idx[i];
            if (j == -1 || !alive[j] || tok[i] != a || tok[j] != b) continue;
            int left = prev_idx[i];
            int right = next_idx[j];
            if (left != -1 && alive[left]) bump(pack_pair(tok[left], a), -1);
            if (right != -1 && alive[right]) bump(pack_pair(b, tok[right]), -1);

            tok[i] = new_id;
            alive[j] = 0;
            next_idx[i] = right;
            if (right != -1) prev_idx[right] = i;

            if (left != -1 && alive[left]) bump(pack_pair(tok[left], new_id), +1, left);
            if (right != -1 && alive[right]) bump(pack_pair(new_id, tok[right]), +1, i);
        }
        counts[best_key] = 0;
        positions.erase(best_key);

        std::sort(dirty_keys.begin(), dirty_keys.end());
        dirty_keys.erase(std::unique(dirty_keys.begin(), dirty_keys.end()), dirty_keys.end());
        for (uint64_t k : dirty_keys) {
            auto it = counts.find(k);
            if (it != counts.end() && it->second >= 2) heap.push({it->second, k});
        }

        if ((merge_idx + 1) % 1000 == 0) {
            std::cerr << "[BPE] Merge " << (merge_idx + 1) << "/" << num_merges
                      << " | Vocab: " << token_to_id_.size() << "\n";
        }
    }

    cached_merge_count_ = static_cast<size_t>(-1);
    std::cerr << "[BPE] Training complete. Vocabulary size: " << token_to_id_.size() << "\n";
}

std::unordered_map<std::string, int> BPETokenizer::count_pairs(
    const std::vector<std::vector<std::string>>& token_sequences
) const {
    std::unordered_map<std::string, int> pair_counts;

    for (const auto& seq : token_sequences) {
        for (size_t i = 0; i + 1 < seq.size(); i++) {
            std::string pair = pair_key(seq[i], seq[i+1]);
            pair_counts[pair]++;
        }
    }

    return pair_counts;
}

std::vector<std::string> BPETokenizer::apply_merges(const std::vector<std::string>& tokens) const {
    std::vector<std::string> result = tokens;

    // Apply merges in order of priority
    for (const auto& merge : merges_) {
        auto [token1, token2] = split_pair(merge.pair);

        std::vector<std::string> new_result;
        for (size_t i = 0; i < result.size(); i++) {
            if (i + 1 < result.size() && result[i] == token1 && result[i+1] == token2) {
                new_result.push_back(merge.merged);
                i++;  // Skip next token
            } else {
                new_result.push_back(result[i]);
            }
        }
        result = new_result;
    }

    return result;
}

void BPETokenizer::ensure_merge_lookup() const {
    if (cached_merge_count_ == merges_.size()) return;
    merge_lookup_.clear();
    merge_lookup_.reserve(merges_.size() * 2 + 16);
    for (const auto& merge : merges_) {
        auto [left, right] = split_pair(merge.pair);
        auto itl = token_to_id_.find(left);
        auto itr = token_to_id_.find(right);
        auto itm = token_to_id_.find(merge.merged);
        if (itl != token_to_id_.end() && itr != token_to_id_.end() && itm != token_to_id_.end()) {
            uint64_t key = pack_pair(itl->second, itr->second);
            auto ex = merge_lookup_.find(key);
            if (ex == merge_lookup_.end() || merge.priority < ex->second.first) {
                merge_lookup_[key] = {merge.priority, itm->second};
            }
        }
    }
    cached_merge_count_ = merges_.size();
}

std::vector<int> BPETokenizer::encode(const std::string& text) const {
    if (text.empty()) return {};
    ensure_merge_lookup();
    std::vector<int> ids;
    ids.reserve(text.size());
    for (unsigned char c : text) ids.push_back(4 + static_cast<int>(c));
    if (merge_lookup_.empty() || ids.size() < 2) return ids;

    // Doubly-linked list + min-heap of merge priorities: O(N log N) regardless of vocab size!
    const int n = static_cast<int>(ids.size());
    std::vector<int> prev_i(n), next_i(n);
    std::vector<uint8_t> alive(n, 1);
    for (int i = 0; i < n; ++i) {
        prev_i[i] = i - 1;
        next_i[i] = (i + 1 < n) ? i + 1 : -1;
    }
    struct Entry { int prio, pos, a, b; bool operator>(const Entry& o) const { return prio > o.prio || (prio == o.prio && pos > o.pos); } };
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> pq;
    auto push_if_merge = [&](int pos) {
        int j = next_i[pos];
        if (j == -1 || !alive[pos] || !alive[j]) return;
        auto it = merge_lookup_.find(pack_pair(ids[pos], ids[j]));
        if (it != merge_lookup_.end()) pq.push({it->second.first, pos, ids[pos], ids[j]});
    };
    for (int i = 0; i + 1 < n; ++i) push_if_merge(i);

    while (!pq.empty()) {
        Entry e = pq.top();
        pq.pop();
        if (!alive[e.pos]) continue;
        int j = next_i[e.pos];
        if (j == -1 || !alive[j] || ids[e.pos] != e.a || ids[j] != e.b) continue;
        auto it = merge_lookup_.find(pack_pair(e.a, e.b));
        if (it == merge_lookup_.end() || it->second.first != e.prio) continue;

        ids[e.pos] = it->second.second;
        alive[j] = 0;
        int right = next_i[j];
        next_i[e.pos] = right;
        if (right != -1) prev_i[right] = e.pos;
        if (prev_i[e.pos] != -1) push_if_merge(prev_i[e.pos]);
        if (right != -1) push_if_merge(e.pos);
    }

    std::vector<int> out;
    out.reserve(n);
    for (int cur = 0; cur != -1; cur = next_i[cur]) {
        if (alive[cur]) out.push_back(ids[cur]);
    }
    return out;
}

std::string BPETokenizer::decode(const std::vector<int>& tokens) const {
    std::string result;
    for (int token_id : tokens) {
        // Skip special tokens
        if (token_id == pad_token_id_ || token_id == bos_token_id_ || token_id == eos_token_id_) {
            continue;
        }

        auto it = id_to_token_.find(token_id);
        if (it != id_to_token_.end()) {
            result += it->second;
        } else {
            result += "<UNK>";
        }
    }
    return result;
}

std::string BPETokenizer::token_to_string(int token_id) const {
    auto it = id_to_token_.find(token_id);
    return (it != id_to_token_.end()) ? it->second : "<UNK>";
}

int BPETokenizer::string_to_token(const std::string& token) const {
    auto it = token_to_id_.find(token);
    return (it != token_to_id_.end()) ? it->second : unk_token_id_;
}

void BPETokenizer::save(const std::string& path) const {
    std::ofstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Cannot save tokenizer: " + path);
    }

    file.write(reinterpret_cast<const char*>(&vocab_format), sizeof(vocab_format));
    // Write vocab size
    int vocab_size = token_to_id_.size();
    file.write(reinterpret_cast<const char*>(&vocab_size), sizeof(vocab_size));

    // Write tokens
    for (const auto& [token, id] : token_to_id_) {
        int token_len = token.size();
        file.write(reinterpret_cast<const char*>(&token_len), sizeof(token_len));
        file.write(token.data(), token_len);
        file.write(reinterpret_cast<const char*>(&id), sizeof(id));
    }

    // Write merges
    int num_merges = merges_.size();
    file.write(reinterpret_cast<const char*>(&num_merges), sizeof(num_merges));
    for (const auto& merge : merges_) {
        int pair_len = merge.pair.size();
        file.write(reinterpret_cast<const char*>(&pair_len), sizeof(pair_len));
        file.write(merge.pair.data(), pair_len);

        int merged_len = merge.merged.size();
        file.write(reinterpret_cast<const char*>(&merged_len), sizeof(merged_len));
        file.write(merge.merged.data(), merged_len);

        file.write(reinterpret_cast<const char*>(&merge.priority), sizeof(merge.priority));
    }

    file.close();
    if (!file) throw std::runtime_error("Failed to save tokenizer: " + path);
    std::cerr << "[BPE] Saved tokenizer to " << path << "\n";
}

void BPETokenizer::load(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot load tokenizer: " + path);
    auto read_int = [&]() {
        int value = 0;
        if (!file.read(reinterpret_cast<char*>(&value), sizeof(value))) throw std::runtime_error("Truncated tokenizer: " + path);
        return value;
    };
    auto read_string = [&]() {
        int length = read_int();
        if (length < 0 || length > 1024 * 1024) throw std::runtime_error("Invalid tokenizer symbol length");
        std::string value(length, '\0');
        if (!file.read(value.data(), length)) throw std::runtime_error("Truncated tokenizer: " + path);
        return value;
    };
    int header = read_int();
    if (header != vocab_format) throw std::runtime_error("Legacy or unsupported tokenizer; retrain in a new state directory");
    int vocab_size = read_int();
    if (vocab_size < 260 || vocab_size > 1000000) throw std::runtime_error("Invalid tokenizer vocabulary size");
    token_to_id_.clear(); id_to_token_.clear(); merges_.clear();
    for (int i = 0; i < vocab_size; ++i) {
        auto token = read_string();
        int id = read_int();
        if (id < 0 || id >= vocab_size || token_to_id_.count(token) || id_to_token_.count(id))
            throw std::runtime_error("Invalid or duplicate tokenizer ID");
        token_to_id_[token] = id;
        id_to_token_[id] = token;
    }
    int count = read_int();
    if (count < 0 || count > 1000000) throw std::runtime_error("Invalid tokenizer merge count");
    for (int i = 0; i < count; ++i) {
        Merge merge{read_string(), read_string(), read_int()};
        auto [left, right] = split_pair(merge.pair);
        if (left + right != merge.merged || !token_to_id_.count(left) || !token_to_id_.count(right) || !token_to_id_.count(merge.merged))
            throw std::runtime_error("Invalid tokenizer merge");
        merges_.push_back(std::move(merge));
    }
    cached_merge_count_ = static_cast<size_t>(-1);
    std::cerr << "[BPE] Loaded tokenizer (vocab: " << token_to_id_.size() << ", merges: " << merges_.size() << ")\n";
}
