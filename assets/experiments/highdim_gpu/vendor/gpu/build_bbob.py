"""Build separate implementation; leave frozen reference sources/binary intact."""
from pathlib import Path
import shutil, hashlib, json, subprocess
R=Path(__file__).resolve().parent
REF=R.parent/'sources/bbob_native'
D=R/'build/bbob'
D.mkdir(parents=True,exist_ok=True)
shutil.copytree(REF/'native',D/'native',dirs_exist_ok=True)
def change(name,old,new):
 p=D/name;s=p.read_text();assert s.count(old)==1,(name,old[:80],s.count(old));p.write_text(s.replace(old,new))
shutil.copy2(R/'accel.hpp',D/'native/accel.hpp')
change('native/transformations.hpp','#include "random.hpp"','#include "random.hpp"\n#include "accel.hpp"')
change('native/transformations.hpp','            auto temp_x = x;','            if(exact_accel::matvec(x,m,b))return;\n            auto temp_x = x;')
change('native/bbob/bbob_problem.hpp', '#include "../permutation.hpp"', '#include "../permutation.hpp"\n#include "../rotation_cache.hpp"')
change('native/bbob/bbob_problem.hpp','transformation_matrix(n_variables, std::vector<double>(n_variables)), transformation_base(n_variables),\n                second_transformation_matrix(n_variables, std::vector<double>(n_variables)),\n                first_rotation(compute_rotation(seed + 1000000, n_variables)),\n                second_rotation(compute_rotation(seed, n_variables))','transformation_base(n_variables)')
change('native/bbob/bbob_problem.hpp','                transformation_matrix = first_rotation;', '''                const bool dense = problem_id == 6 || problem_id == 13 ||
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
                if (!dense) return;''')
change('native/bbob/bbob_problem.hpp','''                std::vector<double> second_columns(
                    static_cast<size_t>(n_variables) * n_variables
                );
''','')
change('native/bbob/bbob_problem.hpp','''                for (auto j = 0; j < n_variables; ++j)
                    for (auto k = 0; k < n_variables; ++k)''','''                if (exact_accel::callback) {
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
                    for (auto k = 0; k < n_variables; ++k)''')
change('native/bbob/bbob_problem.hpp','''                // The random stream already stores each matrix column''','''                if (exact_accel::callback) {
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
                // The random stream already stores each matrix column''')
# F7 and F24 express two rotations manually; preserve every scalar operation's
# order, including the F7 reference's rounded x0 behavior.
change('native/bbob/step_ellipsoid.hpp','    protected:', '    std::vector<std::vector<double>> weighted_second_;\n    std::vector<double> zeros_;\n    protected:')
p=D/'native/bbob/step_ellipsoid.hpp';s=p.read_text();a=s.index('            for (auto i = 0;',s.index('auto x0 = 0.0;'));b=s.index('            return x0;',a)
s=s[:a]+'''            auto projected=x;
            transformation::variables::subtract(projected,this->optimum_.x);
            transformation::variables::affine(projected,weighted_second_,zeros_);
            for(int i=0;i<this->meta_data_.n_variables;++i){
                this->transformation_state_.transformation_base[i]=projected[i];
                x0=this->transformation_state_.transformation_base.at(0);
                auto& v=this->transformation_state_.transformation_base[i];
                v=fabs(v)>.5?floor(v+.5):floor(alpha*v+.5)/alpha;
            }
'''+s[b:]
s=s.replace('            const auto x0 = compute_projection(x);','            const auto x0 = compute_projection(x);\n            auto rotated=this->transformation_state_.transformation_base;\n            transformation::variables::affine(rotated,this->transformation_state_.first_rotation,zeros_);')
a=s.index('                auto projection_sum = 0.0;');b=s.index('                result +=',a);s=s[:a]+'                auto projection_sum = rotated[i];\n\n'+s[b:]
needle='                                                               this->transformation_state_.exponents[i]));'
assert s.count(needle)==1;s=s.replace(needle,needle+'''
            zeros_.assign(n_variables,0.0);weighted_second_=this->transformation_state_.second_rotation;
            for(int i=0;i<n_variables;++i)for(int j=0;j<n_variables;++j)
                weighted_second_[i][j]=this->transformation_state_.conditions[i]*this->transformation_state_.second_rotation[i][j];''');p.write_text(s)
change('native/bbob/lunacek_bi_rastrigin.hpp','    protected:', '    std::vector<std::vector<double>> weighted_second_;\n    std::vector<double> zeros_;\n    protected:')
p=D/'native/bbob/lunacek_bi_rastrigin.hpp';s=p.read_text();a=s.index('            /* affine transformation */');b=s.index('                const auto out_of_bounds',a)
s=s[:a]+'''            for(int j=0;j<this->meta_data_.n_variables;++j)transformation_base[j]=x_hat[j]-mu0;
            transformation::variables::affine(transformation_base,weighted_second_,zeros_);
            z=transformation_base;
            transformation::variables::affine(z,this->transformation_state_.first_rotation,zeros_);
            for (auto i = 0; i < this->meta_data_.n_variables; ++i)
            {
'''+s[b:]
needle='                this->transformation_state_.conditions[i] = pow(sqrt(100.), this->transformation_state_.exponents[i]);\n            }'
assert s.count(needle)==1;s=s.replace(needle,needle+'''
            zeros_.assign(n_variables,0.0);weighted_second_=this->transformation_state_.second_rotation;
            for(int i=0;i<n_variables;++i)for(int j=0;j<n_variables;++j)
                weighted_second_[i][j]=this->transformation_state_.conditions[i]*this->transformation_state_.second_rotation[i][j];''');p.write_text(s)
p=D/'native/bbob/gallagher101.hpp';s=p.read_text();needle='            auto penalty = 0.;';s=s.replace(needle,needle+'\n            x_transformed=x;\n            transformation::variables::affine(x_transformed,this->transformation_state_.second_rotation,std::vector<double>(x.size(),0.0));',1)
needle='                x_transformed[i] = std::inner_product(x.begin(), x.end(),\n                                                      this->transformation_state_.second_rotation[i].begin(), 0.0);'
assert s.count(needle)==1;s=s.replace(needle,'');p.write_text(s)
change('native/bbob/gallagher101.hpp','''            const double bound_scaler = this->box_size_ / 5.;''','''            const double bound_scaler = this->box_size_ / 5.;
            if (exact_accel::callback) {
                const auto d = static_cast<size_t>(n_variables);
                std::vector<double> inputs(random_numbers.size()), values(inputs.size());
                for (size_t i=0; i<inputs.size(); ++i) inputs[i]=b*random_numbers[i]-c;
                const auto& m=this->transformation_state_.second_rotation;
                auto flat=exact_accel::transpose_flat(m);
                int rc=exact_accel::callback(&m,flat.data(),inputs.data(),nullptr,values.data(),d,number_of_peaks);
                if (rc) throw std::runtime_error("Gallagher initial matrix product failed");
                for (size_t i=0; i<d; ++i) {
                    this->optimum_.x[i] = bound_scaler * (b*random_numbers[i]-c);
                    for (int j=0; j<number_of_peaks; ++j)
                        x_transformation_[i][j] = j ? values[j*d+i] : values[i]*bound_scaler;
                }
                return;
            }''')
change('native/api.cpp','extern "C" {','''extern "C" {
void* bbob_create_accel(int fid, int instance, int d, exact_accel::Callback fn) noexcept {
    try { last_error.clear(); exact_accel::Binding binding(fn); return create(fid,instance,d); }
    catch(const std::exception& e) { last_error=e.what(); return nullptr; }
    catch(...) { last_error="BBOB construction failed"; return nullptr; }
}
int bbob_eval_accel(void* ptr, const double* x, size_t n, double* y, exact_accel::Callback fn) noexcept {
    try {
        last_error.clear();
        exact_accel::Binding binding(fn);
        auto& f = *static_cast<local_bbob::BBOB*>(ptr);
        const int fid=f.meta_data().problem_id;
        exact_accel::evaluate(f,x,n,y,!(fid<=5 || fid==8 || fid==20));
        return 0;
    } catch(const std::exception& e) { last_error=e.what(); return -1; }
    catch(...) { last_error="BBOB evaluation failed"; return -1; }
}
''')
shutil.copy2(R/'rotation_cache.hpp',D/'native/rotation_cache.hpp')
args=['g++','-std=c++17','-O3','-DNDEBUG','-fPIC','-shared','-ffp-contract=off',str(D/'native/api.cpp'),'-o',str(D/'libbbob_gpu.tmp.so')]
subprocess.run(args,check=True)
(D/'libbbob_gpu.tmp.so').replace(D/'libbbob_gpu.so')
print(json.dumps(dict(bbob_library=str(D/'libbbob_gpu.so'),
    sha256=hashlib.sha256((D/'libbbob_gpu.so').read_bytes()).hexdigest())),flush=True)
