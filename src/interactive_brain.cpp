#include "mini_transformer.h"
#include "next_token.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {
struct Options {
    bool train = false;
    bool tiny = false;
    bool auto_config = false;
    bool chat = false;
    int steps = 100;
    int merges = 256;
    int max_tokens = 50;
    int top_k = 40;
    float temp = 0.7f;
    fs::path data = "brain_data";
    fs::path state = "models/v3";
};

void usage() {
    std::cout << "Compress Bridge - experimental independent language model\n"
              << "Usage: interactive_brain [--train] [--tiny] [--auto-config] [--chat]\n"
              << "       [--steps N] [--merges N] [--max-tokens N] [--top-k N] [--temp F]\n"
              << "       [--data PATH] [--state PATH]\n"
              << "Run from the repository root. Train first; inference never trains automatically.\n";
}

int positive_int(const std::string& value, bool allow_zero = false) {
    std::size_t end = 0;
    int n = std::stoi(value, &end);
    if (end != value.size() || n < (allow_zero ? 0 : 1)) throw std::invalid_argument("Invalid number: " + value);
    return n;
}

float positive_float(const std::string& value) {
    std::size_t end = 0;
    float f = std::stof(value, &end);
    if (end != value.size() || !std::isfinite(f) || f <= 0.0f) throw std::invalid_argument("Invalid temperature: " + value);
    return f;
}

Options parse(int argc, char** argv) {
    Options opts;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--train") opts.train = true;
        else if (arg == "--tiny") opts.tiny = true;
        else if (arg == "--auto-config") opts.auto_config = true;
        else if (arg == "--chat") opts.chat = true;
        else if (arg == "--steps" || arg == "--merges" || arg == "--max-tokens" ||
                 arg == "--top-k" || arg == "--temp" || arg == "--data" || arg == "--state") {
            if (i + 1 == argc) throw std::invalid_argument("Missing value for " + arg);
            std::string value = argv[++i];
            if (arg == "--steps") opts.steps = positive_int(value);
            else if (arg == "--merges") opts.merges = positive_int(value, true);
            else if (arg == "--max-tokens") opts.max_tokens = positive_int(value);
            else if (arg == "--top-k") opts.top_k = positive_int(value);
            else if (arg == "--temp") opts.temp = positive_float(value);
            else if (arg == "--data") opts.data = value;
            else opts.state = value;
        } else throw std::invalid_argument("Unknown option: " + arg);
    }
    return opts;
}

std::vector<std::string> load_corpus(const fs::path& path) {
    std::vector<fs::path> files;
    if (fs::is_regular_file(path)) files.push_back(path);
    else if (fs::is_directory(path)) {
        for (const auto& entry : fs::recursive_directory_iterator(path)) {
            if (!entry.is_regular_file()) continue;
            auto ext = entry.path().extension();
            if (ext == ".txt" || ext == ".md" || ext == ".json") files.push_back(entry.path());
        }
    } else throw std::runtime_error("Corpus not found: " + path.string());
    std::sort(files.begin(), files.end());
    std::vector<std::string> corpus;
    for (const auto& file : files) {
        std::ifstream in(file);
        if (!in) throw std::runtime_error("Cannot read " + file.string());
        std::string line;
        while (std::getline(in, line)) if (line.find_first_not_of(" \t\r\n") != std::string::npos) corpus.push_back(line);
    }
    if (corpus.empty()) throw std::runtime_error("Corpus is empty");
    std::cout << "Corpus: " << files.size() << " files, " << corpus.size() << " nonempty lines\n";
    return corpus;
}

TransformerConfig make_config(const Options& opts, const BPETokenizer& tokenizer) {
    TransformerConfig c;
    c.vocab_size = tokenizer.vocab_size();
    c.embedding_dim = opts.tiny ? 32 : 256;
    c.num_layers = opts.tiny ? 1 : 4;
    c.num_heads = opts.tiny ? 4 : 8;
    c.ff_dim = c.embedding_dim * 4;
    c.max_seq_length = opts.tiny ? 32 : 128;
    return c;
}

TransformerConfig read_checkpoint_config(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open model: " + path.string());
    int header[7] = {};
    in.read(reinterpret_cast<char*>(header), sizeof(header));
    if (!in || (header[0] != -3 && header[0] != -4)) throw std::runtime_error("Unsupported or legacy model checkpoint: " + path.string());
    TransformerConfig c;
    c.vocab_size = header[1];
    c.embedding_dim = header[2];
    c.num_layers = header[3];
    c.num_heads = header[4];
    c.ff_dim = header[5];
    c.max_seq_length = header[6];
    if (c.vocab_size < 1 || c.embedding_dim < 1 || c.num_layers < 1 || c.num_heads < 1 ||
        c.embedding_dim % c.num_heads != 0 || c.ff_dim < 1 || c.max_seq_length < 1) {
        throw std::runtime_error("Invalid checkpoint config in " + path.string());
    }
    return c;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
            usage(); return 0;
        }
        auto opts = parse(argc, argv);
        auto vocab = opts.state / "tokenizer.bin";
        auto weights = opts.state / "weights.bin";
        const bool resume = fs::exists(weights) && fs::exists(vocab);
        if (fs::exists(weights) != fs::exists(vocab)) throw std::runtime_error("Incomplete checkpoint in " + opts.state.string());
        if (!opts.train && !resume) throw std::runtime_error("No trained checkpoint. Run with --train first.");
        std::vector<std::string> corpus;
        if (opts.train) corpus = load_corpus(opts.data);
        BPETokenizer tokenizer(32000);
        if (resume) tokenizer.load(vocab.string());
        else tokenizer.train(corpus, opts.merges);
        auto config = (resume && opts.auto_config) ? read_checkpoint_config(weights) : make_config(opts, tokenizer);
        if (resume && opts.auto_config && config.vocab_size != tokenizer.vocab_size())
            throw std::runtime_error("Checkpoint vocabulary size does not match tokenizer.bin");
        MiniTransformer model(config);
        if (resume) model.load(weights.string());
        if (opts.train) {
            std::cout << "Training next-token prediction (full FP32 backpropagation), " << opts.steps << " updates.\n";
            std::mt19937 rng(42);
            std::uniform_int_distribution<std::size_t> pick(0, corpus.size() - 1);
            double total_loss = 0;
            for (int step = 1; step <= opts.steps; ++step) {
                auto tokens = tokenizer.encode(corpus[pick(rng)]);
                tokens.insert(tokens.begin(), tokenizer.get_bos_token());
                tokens.push_back(tokenizer.get_eos_token());
                auto examples = next_token_examples(tokens, config.max_seq_length);
                std::uniform_int_distribution<std::size_t> choose(0, examples.size() - 1);
                const auto& sample = examples[choose(rng)];
                float loss = model.training_step(sample.input, sample.target, 0.01f);
                if (!std::isfinite(loss)) throw std::runtime_error("Non-finite training loss; checkpoint not saved");
                total_loss += loss;
                if (step == 1 || step % 10 == 0 || step == opts.steps)
                    std::cout << "Step " << step << '/' << opts.steps << " | mean train loss: " << total_loss / step << '\n';
            }
            fs::create_directories(opts.state);
            tokenizer.save(vocab.string());
            model.save(weights.string());
            std::cout << "Training complete: " << opts.state.string() << '\n';
            return 0;
        }
        if (opts.chat) {
            std::cout << "Multi-turn chat mode (<|user|> / <|assistant|>). Type 'reset' to clear or 'exit' to quit.\n";
            std::vector<std::pair<std::string, std::string>> turns;
            std::string prompt;
            while (std::cout << "\nyou> " && std::getline(std::cin, prompt)) {
                if (prompt == "exit" || prompt == "quit") break;
                if (prompt == "reset") { turns.clear(); std::cout << "(history cleared)\n"; continue; }
                if (prompt.empty()) continue;
                try {
                    std::string full;
                    auto build_prompt = [&]() {
                        std::string s;
                        for (const auto& t : turns) s += "<|user|> " + t.first + " <|assistant|> " + t.second + " ";
                        s += "<|user|> " + prompt + " <|assistant|> ";
                        return s;
                    };
                    full = build_prompt();
                    // Trim oldest turns if prompt approaches model context limit.
                    const std::size_t budget = config.max_seq_length > 8 ? static_cast<std::size_t>(config.max_seq_length - 8) : 1;
                    while (!turns.empty() && tokenizer.encode(full).size() >= budget) {
                        turns.erase(turns.begin());
                        full = build_prompt();
                    }
                    std::string reply = model.generate(full, tokenizer, opts.max_tokens, opts.temp, opts.top_k);
                    auto stop = reply.find("<|user|>");
                    if (stop != std::string::npos) reply = reply.substr(0, stop);
                    turns.emplace_back(prompt, reply);
                    std::cout << "ai> " << reply << '\n';
                } catch (const std::invalid_argument& e) {
                    std::cerr << e.what() << '\n';
                }
            }
            return 0;
        }
        std::cout << "Experimental local text continuation. Type exit to quit.\n";
        std::string prompt;
        while (std::cout << "\n> " && std::getline(std::cin, prompt)) {
            if (prompt == "exit" || prompt == "quit") break;
            if (prompt.empty()) continue;
            try {
                // Append a trailing space on raw continuations to match trailing-space BPE tokens.
                std::string padded = prompt;
                if (!padded.empty() && padded.back() != ' ' && padded.back() != '\n' && padded.back() != '\t') {
                    padded.push_back(' ');
                }
                std::cout << model.generate(padded, tokenizer, opts.max_tokens, opts.temp, opts.top_k) << '\n';
            } catch (const std::invalid_argument& e) {
                std::cerr << e.what() << '\n';
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
