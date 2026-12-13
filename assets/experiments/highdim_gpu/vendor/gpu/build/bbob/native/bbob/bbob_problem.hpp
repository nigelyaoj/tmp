// Extracted from IOH 0.3.22 (BSD-3-Clause); see LICENSE.IOH and PROVENANCE.json.
#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include "../transformations.hpp"
#include "../permutation.hpp"
#include "../rotation_cache.hpp"

namespace local_bbob {
struct Optimum { std::vector<double> x; double y; };
struct MetaData { int problem_id; int instance; int n_variables; std::string name; };
struct Bounds { double weight = 1.0; bool enforced = false; };

// Only the deterministic numerical state required by F1-F24 is retained.
// No registration, IOH library, logger, suite factory or data download is used.
class BBOB {
protected:
    MetaData meta_data_;
    Bounds bounds_;
    Optimum optimum_;
struct TransformationState
        {
            //! The seed
            unsigned long seed;

            //! A vector with exponents
            std::vector<double> exponents{};

            //! A vector with conditions
            std::vector<double> conditions{};

            //! Main transformation matrix
            std::vector<std::vector<double>> transformation_matrix{};

            //! Main transformation vector
            std::vector<double> transformation_base{};

            //! Second transformation matrix
            std::vector<std::vector<double>> second_transformation_matrix{};

            //! First rotation matrix
            std::vector<std::vector<double>> first_rotation{};

            //! Second rotation matrix
            std::vector<std::vector<double>> second_rotation{};


            /**
             * @brief Construct a new Transformation State object
             *
             * @param problem_id the id of the problem
             * @param instance the instance of the problem
             * @param n_variables the dimension of the problem
             * @param condition the conditioning of the problem
             */
            TransformationState(const long problem_id, const int instance, const int n_variables,
                                const double condition = sqrt(10.0)) :
                seed((problem_id == 4 || problem_id == 18 ? problem_id - 1 : problem_id) + 10000 * instance),
                exponents(n_variables), conditions(n_variables),
                transformation_base(n_variables)
            {
                for (auto i = 0; i < n_variables; ++i)
                    exponents[i] = static_cast<double>(i) / (static_cast<double>(n_variables) - 1);

                const bool dense = problem_id == 6 || problem_id == 13 ||
                    problem_id == 15 || problem_id == 16 || problem_id == 23;
                const bool main = problem_id == 10 || problem_id == 11 || problem_id == 12 ||
                    problem_id == 14 || problem_id == 15 || problem_id == 16 ||
                    problem_id == 17 || problem_id == 18;
                if (dense || main || problem_id == 7 || problem_id == 24)
                    first_rotation = exact_accel::rotation(seed+1000000, n_variables, compute_rotation);
                if (dense || problem_id == 7 || problem_id == 9 || problem_id == 17 ||
                    problem_id == 18 || problem_id == 19 || problem_id == 21 ||
                    problem_id == 22 || problem_id == 24)
                    second_rotation = exact_accel::rotation(seed, n_variables, compute_rotation);
                if (main) transformation_matrix = first_rotation;
                if (dense || problem_id == 9 || problem_id == 17 || problem_id == 18)
                    second_transformation_matrix.assign(n_variables, std::vector<double>(n_variables));
                if (!dense) return;

                // Keep the reference i/j/k accumulation order while making the
                // inner loop contiguous. The previous vector-of-vector column
                // walk is prohibitively cache-inefficient at D=3000.
                std::vector<double> weighted_first(
                    static_cast<size_t>(n_variables) * n_variables
                );
                for (auto i = 0; i < n_variables; ++i)
                    for (auto k = 0; k < n_variables; ++k)
                        weighted_first[static_cast<size_t>(i) * n_variables + k] =
                            first_rotation[i][k] * pow(condition, exponents[k]);
                if (exact_accel::callback) {
                    std::vector<double> flat_second(weighted_first.size()), out(weighted_first.size());
                    for (int k=0; k<n_variables; ++k)
                        std::copy(second_rotation[k].begin(),second_rotation[k].end(),
                            flat_second.begin() + static_cast<size_t>(k)*n_variables);
                    int rc = exact_accel::callback(&second_rotation,flat_second.data(),
                        weighted_first.data(),nullptr,out.data(),n_variables,n_variables);
                    if (rc) throw std::runtime_error("BBOB initial matrix product failed");
                    exact_accel::callback(&second_rotation,nullptr,nullptr,nullptr,nullptr,0,0);
                    for (int i=0; i<n_variables; ++i)
                        std::copy_n(out.begin()+static_cast<size_t>(i)*n_variables,n_variables,
                            second_transformation_matrix[i].begin());
                    return;
                }
                std::vector<double> second_columns(static_cast<size_t>(n_variables)*n_variables);
                for (auto j = 0; j < n_variables; ++j)
                    for (auto k = 0; k < n_variables; ++k)
                        second_columns[static_cast<size_t>(j) * n_variables + k] =
                            second_rotation[k][j];
                for (auto i = 0; i < n_variables; ++i)
                    for (auto j = 0; j < n_variables; ++j)
                    {
                        double value = 0.0;
                        const auto row = static_cast<size_t>(i) * n_variables;
                        const auto column = static_cast<size_t>(j) * n_variables;
                        for (auto k = 0; k < n_variables; ++k)
                            value += weighted_first[row + k] * second_columns[column + k];
                        second_transformation_matrix[i][j] = value;
                    }
            }

            /**
             * @brief Compute a rotation for a problem
             *
             * @param rotation_seed the seed of the rotation
             * @param n_variables the dimension of the problem
             * @return std::vector<std::vector<double>> the rotation
             */
            [[nodiscard]] static std::vector<std::vector<double>> compute_rotation(const long rotation_seed,
                                                                                   const int n_variables)
            {
                auto matrix_columns =
                    common::random::bbob2009::normal(static_cast<size_t>(n_variables) * n_variables, rotation_seed);
                auto matrix = std::vector<std::vector<double>>(n_variables, std::vector<double>(n_variables));

                if (exact_accel::callback) {
                    const size_t d=n_variables;
                    std::vector<double> flat(d*d);
                    for (size_t i=0;i<d;++i)
                        for(size_t j=0;j<d;++j) flat[i*d+j]=matrix_columns[j*d+i];
                    int rc=exact_accel::callback(nullptr,nullptr,flat.data(),nullptr,flat.data(),d,-1);
                    if (rc) throw std::runtime_error("BBOB rotation generation failed");
                    for (size_t i=0;i<d;++i)
                        std::copy_n(flat.begin()+i*d,d,matrix[i].begin());
                    return matrix;
                }
                // The random stream already stores each matrix column
                // contiguously. Apply the same modified Gram-Schmidt operation
                // order directly to that layout, then reshape once at the end.
                for (long i = 0; i < n_variables; i++)
                {
                    for (long j = 0; j < i; j++)
                    {
                        auto prod = 0.0;
                        for (auto k = 0; k < n_variables; k++)
                            prod += matrix_columns[static_cast<size_t>(i) * n_variables + k]
                                * matrix_columns[static_cast<size_t>(j) * n_variables + k];

                        for (auto k = 0; k < n_variables; k++)
                            matrix_columns[static_cast<size_t>(i) * n_variables + k] -=
                                prod * matrix_columns[static_cast<size_t>(j) * n_variables + k];
                    }
                    auto prod = 0.0;
                    for (auto k = 0; k < n_variables; k++)
                    {
                        const auto value =
                            matrix_columns[static_cast<size_t>(i) * n_variables + k];
                        prod += value * value;
                    }

                    for (auto k = 0; k < n_variables; k++)
                        matrix_columns[static_cast<size_t>(i) * n_variables + k] /= sqrt(prod);
                }
                for (auto i = 0; i < n_variables; ++i)
                    for (auto j = 0; j < n_variables; ++j)
                        matrix[i][j] =
                            matrix_columns[static_cast<size_t>(j) * n_variables + i];
                return matrix;
            }
        } transformation_state_;
    double box_size_ = 4.0;
    virtual double evaluate(const std::vector<double>& x) = 0;
    virtual std::vector<double> transform_variables(std::vector<double> x) { return x; }
    void enforce_bounds(double weight) { bounds_.weight = weight; bounds_.enforced = true; }

public:
    BBOB(int fid, int instance, int dimension, const std::string& name,
         double condition = std::sqrt(10.0)):
        meta_data_{fid, instance, dimension, name},
        transformation_state_(fid, instance, dimension, condition) {
        optimum_ = calculate_optimum();
    }
    virtual ~BBOB() = default;
    const MetaData& meta_data() const { return meta_data_; }
    const Optimum& optimum() const { return optimum_; }
    double operator()(const std::vector<double>& x) {
        if (x.size() != static_cast<size_t>(meta_data_.n_variables))
            throw std::invalid_argument("BBOB dimension mismatch");
        for (double xi : x)
            if (!std::isfinite(xi)) return std::numeric_limits<double>::quiet_NaN();
        double y = evaluate(transform_variables(x)) + optimum_.y;
        // IOH applies soft box penalties after the objective shift, on raw x.
        double penalty = 0.0;
        if (bounds_.enforced) {
            double violation = 0.0;
            for (double xi : x) {
                double v = 0.0;
                if (xi > 5.0) v = xi - 5.0;
                else if (xi < -5.0) v = -5.0 - xi;
                violation += v * v;
            }
            penalty = bounds_.weight * std::pow(violation, 1.0);
        }
        return y + penalty;
    }
[[nodiscard]] Optimum calculate_optimum(const int box_size = 4) const
        {
            using namespace common::random::bbob2009;
            
            auto x =
                uniform(meta_data_.n_variables, transformation_state_.seed + (1000000 * (meta_data_.problem_id == 12)));

            const int double_box_size = box_size * 2;
            for (auto &xi : x)
            {
                xi = double_box_size * floor(1e4 * xi) / 1e4 - box_size;
                if (xi == 0.0)
                    xi = -1e-5;
            }

            const auto r1 = normal(1, transformation_state_.seed).at(0);
            const auto r2 = normal(1, transformation_state_.seed + 1).at(0);

            return {x, std::min(1000., std::max(-1000., floor((100. * 100. * r1 / r2) + 0.5) / 100.))};
        }
};
}
