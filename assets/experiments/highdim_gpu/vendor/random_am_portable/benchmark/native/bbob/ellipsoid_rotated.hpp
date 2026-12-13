// Extracted from IOH 0.3.22 (BSD-3-Clause); see LICENSE.IOH and PROVENANCE.json.
#pragma once

#include "ellipsoid.hpp"

namespace local_bbob::functions
{
    //! Rotated ellipsoid problem id 10
    template<typename P = BBOB>
    class EllipsoidRotated final : public EllipsoidBase<P>
    {
    protected:
        //! Transoform variables method
        std::vector<double> transform_variables(std::vector<double> x) override
        {
            using namespace transformation::variables;
            subtract(x, this->optimum_.x);
            affine(x, this->transformation_state_.transformation_matrix,
                                                    this->transformation_state_.transformation_base);
            oscillate(x);
            return x;
        }

    public:
        /**
         * @brief Construct a new Ellipsoid Rotated object
         * 
         * @param instance instance id
         * @param n_variables the dimension of the problem
         */
        EllipsoidRotated(const int instance, const int n_variables) :
            EllipsoidBase<P>(10, instance, n_variables, "EllipsoidRotated")
        {
            static const auto condition = 1.0e6;
            for (auto i = 1; i < this->meta_data_.n_variables; ++i)
                this->transformation_state_.conditions[i] = pow(condition, this->transformation_state_.exponents[i]);
        }
    };
}
