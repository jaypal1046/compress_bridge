#include "mini_transformer.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {
using Matrix = std::vector<std::vector<float>>;
constexpr float kEpsilon = 1e-5f;
Matrix zeros(size_t rows, size_t cols) { return Matrix(rows, std::vector<float>(cols, 0.0f)); }

Matrix matmul(const Matrix& a, const Matrix& b) {
    auto out = zeros(a.size(), b.front().size());
    for (size_t i = 0; i < a.size(); ++i)
        for (size_t k = 0; k < b.size(); ++k)
            for (size_t j = 0; j < b[k].size(); ++j) out[i][j] += a[i][k] * b[k][j];
    return out;
}
void add(Matrix& a, const Matrix& b) {
    for (size_t i = 0; i < a.size(); ++i)
        for (size_t j = 0; j < a[i].size(); ++j) a[i][j] += b[i][j];
}
void add_bias(Matrix& a, const std::vector<float>& bias) {
    for (auto& row : a) for (size_t j = 0; j < bias.size(); ++j) row[j] += bias[j];
}
Matrix bias_gradient(const Matrix& dx) {
    auto grad = zeros(1, dx.front().size());
    for (const auto& row : dx) for (size_t j = 0; j < row.size(); ++j) grad[0][j] += row[j];
    return grad;
}
// dA = dC * B^T, dB = A^T * dC.
Matrix matmul_backward(const Matrix& a, const Matrix& b, const Matrix& dc, Matrix& db) {
    auto da = zeros(a.size(), b.size());
    db = zeros(b.size(), b.front().size());
    for (size_t i = 0; i < a.size(); ++i)
        for (size_t k = 0; k < b.size(); ++k)
            for (size_t j = 0; j < b[k].size(); ++j) {
                da[i][k] += dc[i][j] * b[k][j];
                db[k][j] += a[i][k] * dc[i][j];
            }
    return da;
}
float inverse_rms(const std::vector<float>& x) {
    double sum = 0;
    for (float value : x) sum += static_cast<double>(value) * value;
    return static_cast<float>(1.0 / std::sqrt(sum / x.size() + kEpsilon));
}
Matrix rmsnorm(const Matrix& x, const std::vector<float>& gamma, const std::vector<float>& beta) {
    auto y = x;
    for (size_t t = 0; t < x.size(); ++t) {
        const float r = inverse_rms(x[t]);
        for (size_t i = 0; i < gamma.size(); ++i) y[t][i] = x[t][i] * r * gamma[i] + beta[i];
    }
    return y;
}
Matrix rmsnorm_backward(const Matrix& x, const std::vector<float>& gamma, const Matrix& dy,
                         Matrix& dgamma, Matrix& dbeta) {
    const size_t width = gamma.size();
    auto dx = zeros(x.size(), width);
    dgamma = zeros(1, width); dbeta = zeros(1, width);
    for (size_t t = 0; t < x.size(); ++t) {
        float r = inverse_rms(x[t]);
        double dot = 0;
        for (size_t i = 0; i < width; ++i) dot += dy[t][i] * gamma[i] * x[t][i];
        float correction = static_cast<float>(dot * r * r * r / width);
        for (size_t i = 0; i < width; ++i) {
            dx[t][i] = r * dy[t][i] * gamma[i] - x[t][i] * correction;
            dgamma[0][i] += dy[t][i] * x[t][i] * r;
            dbeta[0][i] += dy[t][i];
        }
    }
    return dx;
}
} // namespace

std::vector<MiniTransformer::ParameterRow> MiniTransformer::parameter_rows() {
    std::vector<ParameterRow> rows;
    auto matrix = [&](const std::string& name, Matrix& m) {
        for (size_t i = 0; i < m.size(); ++i) rows.push_back({name, i, &m[i]});
    };
    auto vector = [&](const std::string& name, std::vector<float>& v) { rows.push_back({name, 0, &v}); };
    matrix("token_embeddings", weights_.token_embeddings);
    matrix("position_embeddings", weights_.position_embeddings);
    matrix("output_projection", weights_.output_projection);
    for (size_t i = 0; i < weights_.layers.size(); ++i) {
        auto& l = weights_.layers[i];
        auto p = "layer." + std::to_string(i) + ".";
        matrix(p + "query", l.query_weight); matrix(p + "key", l.key_weight);
        matrix(p + "value", l.value_weight); matrix(p + "output", l.output_weight);
        matrix(p + "ff1", l.ff1_weight); matrix(p + "ff2", l.ff2_weight);
        vector(p + "ff1_bias", l.ff1_bias); vector(p + "ff2_bias", l.ff2_bias);
        vector(p + "ln1_gamma", l.ln1_gamma); vector(p + "ln1_beta", l.ln1_beta);
        vector(p + "ln2_gamma", l.ln2_gamma); vector(p + "ln2_beta", l.ln2_beta);
    }
    return rows;
}

MiniTransformer::Matrix MiniTransformer::reference_forward_v4(const std::vector<int>& tokens) {
    const size_t n = tokens.size(), d = config_.embedding_dim, heads = config_.num_heads, dh = d / heads;
    if (!n || n > static_cast<size_t>(config_.max_seq_length)) throw std::invalid_argument("Invalid context length");
    if (dh % 2 != 0) throw std::invalid_argument("v4 RoPE requires even head dimension");
    Matrix x = zeros(n, d);
    for (size_t t = 0; t < n; ++t) {
        if (tokens[t] < 0 || tokens[t] >= config_.vocab_size) throw std::invalid_argument("Invalid token ID");
        x[t] = weights_.token_embeddings[tokens[t]];
    }
    auto rms_gamma = [&](const Matrix& inp, const std::vector<float>& gamma) {
        Matrix y = inp;
        for (size_t t = 0; t < inp.size(); ++t) {
            const float r = inverse_rms(inp[t]);
            for (size_t i = 0; i < gamma.size(); ++i) y[t][i] = inp[t][i] * r * gamma[i];
        }
        return y;
    };
    auto apply_rope = [&](Matrix& mat) {
        for (size_t t = 0; t < n; ++t) {
            for (size_t h = 0; h < heads; ++h) {
                const size_t base = h * dh;
                for (size_t i = 0; i < dh; i += 2) {
                    const float inv_freq = std::pow(10000.0f, -static_cast<float>(i) / static_cast<float>(dh));
                    const float angle = static_cast<float>(t) * inv_freq;
                    const float cs = std::cos(angle), sn = std::sin(angle);
                    const float x0 = mat[t][base + i], x1 = mat[t][base + i + 1];
                    mat[t][base + i] = x0 * cs - x1 * sn;
                    mat[t][base + i + 1] = x0 * sn + x1 * cs;
                }
            }
        }
    };
    const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
    for (const auto& l : weights_.layers) {
        // Pre-Norm attention block
        Matrix h1 = rms_gamma(x, l.ln1_gamma);
        Matrix q = matmul(h1, l.query_weight);
        Matrix k = matmul(h1, l.key_weight);
        Matrix v = matmul(h1, l.value_weight);
        apply_rope(q);
        apply_rope(k);
        Matrix attended = zeros(n, d);
        for (size_t h = 0; h < heads; ++h) {
            const size_t begin = h * dh, end = begin + dh;
            for (size_t t = 0; t < n; ++t) {
                std::vector<float> scores(t + 1, 0.0f);
                for (size_t j = 0; j <= t; ++j) {
                    float dot = 0.0f;
                    for (size_t kk = begin; kk < end; ++kk) dot += q[t][kk] * k[j][kk];
                    scores[j] = dot * scale;
                }
                const float mx = *std::max_element(scores.begin(), scores.end());
                float sum = 0.0f;
                for (size_t j = 0; j <= t; ++j) { scores[j] = std::exp(scores[j] - mx); sum += scores[j]; }
                for (size_t j = 0; j <= t; ++j) {
                    const float w = scores[j] / sum;
                    for (size_t kk = begin; kk < end; ++kk) attended[t][kk] += w * v[j][kk];
                }
            }
        }
        add(x, matmul(attended, l.output_weight));

        // Pre-Norm SwiGLU FFN block
        Matrix h2 = rms_gamma(x, l.ln2_gamma);
        Matrix gate = matmul(h2, l.w_gate);
        Matrix up = matmul(h2, l.w_up);
        for (size_t t = 0; t < n; ++t)
            for (size_t j = 0; j < gate[t].size(); ++j)
                gate[t][j] = (gate[t][j] / (1.0f + std::exp(-gate[t][j]))) * up[t][j];
        add(x, matmul(gate, l.w_down));
    }
    return rms_gamma(x, weights_.final_norm_gamma);
}

MiniTransformer::Matrix MiniTransformer::reference_forward(const std::vector<int>& tokens,
                                                             std::vector<ReferenceLayerCache>* caches) {
    if (is_v4_) return reference_forward_v4(tokens);
    size_t n = tokens.size(), d = config_.embedding_dim, heads = config_.num_heads, dh = d / heads;
    if (!n || n > static_cast<size_t>(config_.max_seq_length)) throw std::invalid_argument("Invalid context length");
    Matrix x = zeros(n, d);
    const float embed_scale = std::sqrt(static_cast<float>(d));
    for (size_t t = 0; t < n; ++t) {
        if (tokens[t] < 0 || tokens[t] >= config_.vocab_size) throw std::invalid_argument("Invalid token ID");
        for (size_t j = 0; j < d; ++j)
            x[t][j] = weights_.token_embeddings[tokens[t]][j] * embed_scale + weights_.position_embeddings[t][j];
    }
    if (caches) { caches->clear(); caches->reserve(weights_.layers.size()); }
    const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
    for (const auto& l : weights_.layers) {
        ReferenceLayerCache c;
        c.input = x;
        c.q = matmul(x, l.query_weight); c.k = matmul(x, l.key_weight); c.v = matmul(x, l.value_weight);
        c.attended = zeros(n, d);
        c.attention.resize(heads, zeros(n, n));
        for (size_t h = 0; h < heads; ++h) {
            const size_t begin = h * dh, end = begin + dh;
            auto& a = c.attention[h];
            for (size_t t = 0; t < n; ++t) {
                for (size_t j = 0; j <= t; ++j) {
                    float dot = 0;
                    for (size_t k = begin; k < end; ++k) dot += c.q[t][k] * c.k[j][k];
                    a[t][j] = dot * scale;
                }
                float max = *std::max_element(a[t].begin(), a[t].begin() + t + 1);
                float sum = 0;
                for (size_t j = 0; j <= t; ++j) { a[t][j] = std::exp(a[t][j] - max); sum += a[t][j]; }
                for (size_t j = 0; j <= t; ++j) {
                    a[t][j] /= sum;
                    for (size_t k = begin; k < end; ++k) c.attended[t][k] += a[t][j] * c.v[j][k];
                }
            }
        }
        c.residual1 = matmul(c.attended, l.output_weight); add(c.residual1, x);
        c.norm1 = rmsnorm(c.residual1, l.ln1_gamma, l.ln1_beta);
        c.ff_pre = matmul(c.norm1, l.ff1_weight); add_bias(c.ff_pre, l.ff1_bias);
        c.ff = c.ff_pre;
        for (auto& row : c.ff) for (float& v : row) v = gelu(v);
        c.residual2 = matmul(c.ff, l.ff2_weight); add_bias(c.residual2, l.ff2_bias); add(c.residual2, c.norm1);
        x = rmsnorm(c.residual2, l.ln2_gamma, l.ln2_beta);
        if (caches) caches->push_back(std::move(c));
    }
    return x;
}

float MiniTransformer::reference_gradients(const std::vector<int>& tokens, const std::vector<int>& targets) {
    if (tokens.empty() || tokens.size() != targets.size()) throw std::invalid_argument("Invalid training sequence");
    for (int target : targets) if (target < 0 || target >= config_.vocab_size) throw std::invalid_argument("Invalid target token");
    std::vector<ReferenceLayerCache> caches;
    auto hidden = reference_forward(tokens, &caches);
    auto logits = matmul(hidden, weights_.output_projection);
    auto dlogits = logits;
    double loss = 0;
    for (size_t t = 0; t < targets.size(); ++t) {
        const float max = *std::max_element(logits[t].begin(), logits[t].end());
        double sum = 0;
        for (float& z : dlogits[t]) { z = std::exp(z - max); sum += z; }
        loss += max - logits[t][targets[t]] + std::log(sum);
        for (size_t i = 0; i < dlogits[t].size(); ++i)
            dlogits[t][i] = static_cast<float>((dlogits[t][i] / sum - (i == static_cast<size_t>(targets[t]) ? 1.0 : 0.0)) / targets.size());
    }
    gradients_.clear();
    auto& g = gradients_;
    Matrix dx = matmul_backward(hidden, weights_.output_projection, dlogits, g["output_projection"]);
    const size_t n = tokens.size(), d = config_.embedding_dim, heads = config_.num_heads, dh = d / heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
    for (size_t i = weights_.layers.size(); i-- > 0;) {
        const auto& l = weights_.layers[i]; const auto& c = caches[i]; auto p = "layer." + std::to_string(i) + ".";
        // Final RMSNorm, FFN, and both residual paths.
        Matrix dr2 = rmsnorm_backward(c.residual2, l.ln2_gamma, dx, g[p+"ln2_gamma"], g[p+"ln2_beta"]);
        g[p+"ff2_bias"] = bias_gradient(dr2);
        Matrix dff = matmul_backward(c.ff, l.ff2_weight, dr2, g[p+"ff2"]);
        for (size_t t = 0; t < n; ++t) for (size_t j = 0; j < dff[t].size(); ++j) dff[t][j] *= gelu_derivative(c.ff_pre[t][j]);
        g[p+"ff1_bias"] = bias_gradient(dff);
        Matrix dn1 = matmul_backward(c.norm1, l.ff1_weight, dff, g[p+"ff1"]); add(dn1, dr2);
        Matrix dr1 = rmsnorm_backward(c.residual1, l.ln1_gamma, dn1, g[p+"ln1_gamma"], g[p+"ln1_beta"]);
        Matrix datt = matmul_backward(c.attended, l.output_weight, dr1, g[p+"output"]);
        Matrix dq = zeros(n,d), dk = zeros(n,d), dv = zeros(n,d);
        for (size_t h = 0; h < heads; ++h) {
            const size_t begin = h*dh, end = begin+dh; const auto& a = c.attention[h];
            for (size_t t = 0; t < n; ++t) {
                std::vector<float> da(t+1, 0.0f); float dot = 0;
                for (size_t j = 0; j <= t; ++j) {
                    for (size_t k = begin; k < end; ++k) {
                        da[j] += datt[t][k] * c.v[j][k];
                        dv[j][k] += a[t][j] * datt[t][k];
                    }
                    dot += a[t][j] * da[j];
                }
                for (size_t j = 0; j <= t; ++j) {
                    float ds = scale * a[t][j] * (da[j] - dot);
                    for (size_t k = begin; k < end; ++k) {
                        dq[t][k] += ds * c.k[j][k]; dk[j][k] += ds * c.q[t][k];
                    }
                }
            }
        }
        dx = dr1;
        add(dx, matmul_backward(c.input, l.query_weight, dq, g[p+"query"]));
        add(dx, matmul_backward(c.input, l.key_weight, dk, g[p+"key"]));
        add(dx, matmul_backward(c.input, l.value_weight, dv, g[p+"value"]));
    }
    auto& de = g["token_embeddings"] = zeros(config_.vocab_size, d);
    auto& dp = g["position_embeddings"] = zeros(config_.max_seq_length, d);
    const float embed_scale = std::sqrt(static_cast<float>(d));
    for (size_t t = 0; t < n; ++t) for (size_t j = 0; j < d; ++j) {
        de[tokens[t]][j] += dx[t][j] * embed_scale; dp[t][j] += dx[t][j];
    }
    if (!std::isfinite(loss)) throw std::runtime_error("Non-finite training loss");
    return static_cast<float>(loss / targets.size());
}

void MiniTransformer::apply_reference_gradients(float learning_rate) {
    if (!std::isfinite(learning_rate) || learning_rate < 0) throw std::invalid_argument("Invalid learning rate");
    auto params = parameter_rows();
    double norm2 = 0;
    for (const auto& p : params) for (float g : gradients_.at(p.name).at(p.row)) {
        if (!std::isfinite(g)) throw std::runtime_error("Non-finite gradient: " + p.name);
        norm2 += static_cast<double>(g) * g;
    }
    const double norm = std::sqrt(norm2);
    const float step = learning_rate * static_cast<float>(norm > 1.0 ? 1.0/norm : 1.0);
    for (auto& p : params) {
        const auto& g = gradients_.at(p.name).at(p.row);
        for (size_t j = 0; j < g.size(); ++j) (*p.values)[j] -= step * g[j];
    }
}
