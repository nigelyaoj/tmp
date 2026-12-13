// Extracted from IOH 0.3.22 (BSD-3-Clause); see LICENSE.IOH and PROVENANCE.json.
#pragma once

#include "bbob_problem.hpp"

namespace local_bbob::functions
{   
    //! Step ellipsiod problem id 7
    template<typename P=BBOB>
    class StepEllipsoid final : public P
    {
    std::vector<std::vector<double>> weighted_second_;
    std::vector<double> zeros_;
    protected:
        //! compute project of x
        double compute_projection(const std::vector<double>& x)
        {
            static const auto alpha = 10.0;
            auto x0 = 0.0;
            auto projected=x;
            transformation::variables::subtract(projected,this->optimum_.x);
            transformation::variables::affine(projected,weighted_second_,zeros_);
            for(int i=0;i<this->meta_data_.n_variables;++i){
                this->transformation_state_.transformation_base[i]=projected[i];
                x0=this->transformation_state_.transformation_base.at(0);
                auto& v=this->transformation_state_.transformation_base[i];
                v=fabs(v)>.5?floor(v+.5):floor(alpha*v+.5)/alpha;
            }
            return x0;
        }

        //! Evaluation method
        double evaluate(const std::vector<double> &x) override
        {
            auto result = 0.0;
            auto penalty = 0.0;
            const auto x0 = compute_projection(x);
            auto rotated=this->transformation_state_.transformation_base;
            transformation::variables::affine(rotated,this->transformation_state_.first_rotation,zeros_);

            for (auto i = 0; i < this->meta_data_.n_variables; ++i)
            {
                const auto out_of_bounds = fabs(x[i]) - 5.0;
                if (out_of_bounds > 0.0)
                    penalty += out_of_bounds * out_of_bounds;

                auto projection_sum = rotated[i];

                result += pow(100., this->transformation_state_.exponents[i])
                    * projection_sum * projection_sum;
            }

            result = 0.1 * (fabs(x0) * 1.0e-4 > result ? fabs(x0) * 1.0e-4 : result);
            return result + penalty;
        }

    public:
        /**
         * @brief Construct a new Step Ellipsoid object
         * 
         * @param instance instance id
         * @param n_variables the dimension of the problem
         */
        StepEllipsoid(const int instance, const int n_variables) :
            P(7, instance, n_variables, "StepEllipsoid")
        {
            static const auto condition = 100.;
            for (auto i = 0; i < this->meta_data_.n_variables; ++i)
                this->transformation_state_.conditions[i] = sqrt(pow(condition / 10.,
                                                               this->transformation_state_.exponents[i]));
            zeros_.assign(n_variables,0.0);weighted_second_=this->transformation_state_.second_rotation;
            for(int i=0;i<n_variables;++i)for(int j=0;j<n_variables;++j)
                weighted_second_[i][j]=this->transformation_state_.conditions[i]*this->transformation_state_.second_rotation[i][j];
        }
    };
}
