// Same argmin as NumPy along the neighbor axis, without three [N,N,D] temporaries.
#include <cmath>
#include <limits>
extern "C" void best_neighbor(int n, int d, const double* x, const double* y, double* out) {
    for (int i = 0; i < n; ++i) {
        double best[100];
        for (int k = 0; k < d; ++k) best[k] = std::numeric_limits<double>::infinity();
        for (int j = 0; j < n; ++j) {
            const double diff = y[j] - y[i];
            for (int k = 0; k < d; ++k) {
                const double value = diff / (std::abs(x[j*d+k] - x[i*d+k]) + 1e-5);
                if (value < best[k]) {
                    best[k] = value;
                    out[i*d+k] = x[j*d+k];
                }
            }
        }
    }
}
