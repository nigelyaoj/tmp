// Extracted from IOH 0.3.22 (BSD-3-Clause); see LICENSE.IOH and PROVENANCE.json.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#define IOH_RND_MULTIPLIER 16807 // NOLINT
#define IOH_RND_MODULUS 2147483647 // NOLINT
#define IOH_RND_MODULUS_DIV 127773 // NOLINT
#define IOH_RND_MOD_MULTIPLIER 2836 // NOLINT
#define IOH_PI 3.14159265358979323846 // NOLINT
namespace local_bbob::common::random {
inline long lcg_rand(long seed)
    {
        static auto double_mod_div = static_cast<double>(IOH_RND_MODULUS_DIV);
        const auto double_seed = static_cast<double>(seed);

        const auto seed_mod = static_cast<long>(std::floor(double_seed / double_mod_div));

        seed = static_cast<long>(IOH_RND_MULTIPLIER * (seed - seed_mod * IOH_RND_MODULUS_DIV) -
                                 IOH_RND_MOD_MULTIPLIER * seed_mod);

        if (seed < 0)
            seed = seed + IOH_RND_MODULUS;
        return seed;
    }
namespace bbob2009
    {
        inline std::vector<double> uniform(const size_t n, const unsigned long initial_seed, const double lb = 0,
                                           const double ub = 1)
        {
            auto generators = std::array<unsigned long, 32>();
            auto seed = std::max(initial_seed, {1});

            // Initialize the seed and generator
            for (auto i = 39; i >= 0; i--)
            {
                seed = lcg_rand(seed);
                if (i < 32)
                    generators[i] = seed;
            }


            auto x = std::vector<double>(n);
            auto random_number = static_cast<double>(generators.front());

            for (size_t i = 0; i < n; i++)
            {
                const auto index = static_cast<int>(floor(random_number / 67108865.0));

                seed = lcg_rand(seed);
                random_number = static_cast<double>(generators[index]);
                generators[index] = seed;

                x[i] = random_number / 2.147483647e9;
                if (x[i] == 0.)
                    x[i] = 1e-99;

                x[i] = x[i] * (ub - lb) + lb;
            }
            return x;
        }

        inline std::vector<double> normal(const size_t n, const unsigned long seed, const double lb = 0, const double ub = 1)
        {
            const auto uniform_random = uniform(2 * n, seed);

            std::vector<double> x(n);

            for (size_t i = 0; i < n; i++)
            {
                x[i] = sqrt(-2 * std::log(uniform_random[i])) * cos(2 * IOH_PI * uniform_random[n + i]);
                if (x[i] == 0.)
                    x[i] = 1e-99;
                x[i] = x[i] * (ub - lb) + lb;
            }
            return x;
        } // namespace random
    }
}
