// BBOB 2009 shuffled Park-Miller and Box-Muller initialization.
// Same scalar operations as IOH 0.3.22; no allocation proportional to 2*D*D.
#include <algorithm>
#include <cmath>
#include <cstdint>

struct BBOBStream {
    int64_t state;
    int64_t previous;
    int64_t shuffle[32];
    explicit BBOBStream(int64_t seed) : state(std::max<int64_t>(seed, 1)) {
        for (int i = 39; i >= 0; --i) {
            state = state * 16807 % 2147483647;
            if (i < 32) shuffle[i] = state;
        }
        previous = shuffle[0];
    }
    double next() {
        const int index = previous / 67108865;
        state = state * 16807 % 2147483647;
        previous = shuffle[index];
        shuffle[index] = state;
        return previous ? previous / 2147483647.0 : 1e-99;
    }
};

extern "C" void bbob_normal(double *output, int64_t size, int64_t seed) {
    BBOBStream stream(seed);
    for (int64_t i = 0; i < size; ++i) output[i] = stream.next();
    constexpr double pi = 3.14159265358979323846;
    for (int64_t i = 0; i < size; ++i) {
        const double value = std::sqrt(-2 * std::log(output[i])) * std::cos(2 * pi * stream.next());
        output[i] = value ? value : 1e-99;
    }
}

// Independent scalar reference for checking a new-dimensional GPU initializer.
// This is the native IOH loop order, not an alternative fast initializer.
extern "C" void bbob_reference_mgs(double *columns, int64_t dimension) {
    for (int64_t i = 0; i < dimension; ++i) {
        double *current = columns + i * dimension;
        for (int64_t j = 0; j < i; ++j) {
            const double *previous = columns + j * dimension;
            double product = 0.;
            for (int64_t k = 0; k < dimension; ++k) product += current[k] * previous[k];
            for (int64_t k = 0; k < dimension; ++k) current[k] -= product * previous[k];
        }
        double norm = 0.;
        for (int64_t k = 0; k < dimension; ++k) norm += current[k] * current[k];
        norm = std::sqrt(norm);
        for (int64_t k = 0; k < dimension; ++k) current[k] /= norm;
    }
}
