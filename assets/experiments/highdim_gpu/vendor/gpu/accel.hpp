#pragma once
#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace exact_accel {
using Matrix = std::vector<std::vector<double>>;
using Callback = int (*)(const void*, const double*, const double*, const double*, double*, int, int);
inline thread_local Callback callback = nullptr;
struct Pause {};
struct State {
    const std::vector<std::vector<double>>* replay;
    size_t position = 0;
    const Matrix* matrix = nullptr;
    std::vector<double> x, bias;
};
inline thread_local State* state = nullptr;

inline bool matvec(std::vector<double>& x, const Matrix& m, const std::vector<double>& b) {
    if (!state) return false;
    if (state->position < state->replay->size()) {
        x = (*state->replay)[state->position++];
        return true;
    }
    state->matrix = &m;
    state->x = x;
    state->bias = b;
    throw Pause{};
}

class Binding {
    Callback previous;
public:
    explicit Binding(Callback fn): previous(callback) { callback = fn; }
    ~Binding() { callback = previous; }
};

inline std::vector<double> transpose_flat(const Matrix& m) {
    size_t d = m.size();
    std::vector<double> flat(d * d);
    // Tile the transpose so one large upload is also cache-friendly on the host.
    for (size_t bs = 0; bs < d; bs += 32)
        for (size_t i = 0; i < d; ++i)
            for (size_t j = bs; j < std::min(bs + 32, d); ++j)
                flat[j * d + i] = m[i][j];
    return flat;
}

template<class Problem>
void evaluate(Problem& f, const double* input, size_t n, double* values, bool use_gpu) {
    const size_t d = f.meta_data().n_variables;
    if (!callback || !use_gpu || n == 0) {
        for (size_t i = 0; i < n; ++i)
            values[i] = f(std::vector<double>(input + i*d, input + (i+1)*d));
        return;
    }
    std::vector<std::vector<std::vector<double>>> history(n);
    std::vector<bool> done(n);
    std::vector<double> inputs, bias, outputs;
    std::vector<size_t> indices;
    std::vector<const Matrix*> matrices;
    for (;;) {
        indices.clear(); inputs.clear(); bias.clear(); matrices.clear();
        for (size_t i = 0; i < n; ++i) {
            if (done[i]) continue;
            State call{&history[i]};
            state = &call;
            try {
                values[i] = f(std::vector<double>(input + i*d, input + (i+1)*d));
                state = nullptr;
                done[i] = true;
            } catch (const Pause&) {
                state = nullptr;
                indices.push_back(i);
                inputs.insert(inputs.end(), call.x.begin(), call.x.end());
                bias.insert(bias.end(), call.bias.begin(), call.bias.end());
                matrices.push_back(call.matrix);
            } catch (...) {
                state = nullptr;
                throw;
            }
        }
        if (indices.empty()) break;
        outputs.resize(inputs.size());
        size_t start = 0;
        while (start < indices.size()) {
            size_t end = start + 1;
            while (end < indices.size() && matrices[end] == matrices[start]) ++end;
            const Matrix& matrix = *matrices[start];
            // The callback asks for the coefficients only on the first use.
            int rc = callback(&matrix, nullptr, inputs.data() + start*d,
                              bias.data() + start*d, outputs.data() + start*d, d, end-start);
            if (rc == 1) {
                const auto flat = transpose_flat(matrix);
                rc = callback(&matrix, flat.data(), inputs.data() + start*d,
                              bias.data() + start*d, outputs.data() + start*d, d, end-start);
            }
            if (rc) throw std::runtime_error("BBOB GPU affine failed");
            start = end;
        }
        for (size_t i = 0; i < indices.size(); ++i)
            history[indices[i]].emplace_back(outputs.begin() + i*d, outputs.begin() + (i+1)*d);
    }
}
}
