// C ABI for the local BBOB sources. Compiles with the C++ standard library only.
#include <exception>
#include <string>
#include <cstddef>
#include "bbob/attractive_sector.hpp"
#include "bbob/bent_cigar.hpp"
#include "bbob/bueche_rastrigin.hpp"
#include "bbob/different_powers.hpp"
#include "bbob/discus.hpp"
#include "bbob/ellipsoid.hpp"
#include "bbob/ellipsoid_rotated.hpp"
#include "bbob/gallagher101.hpp"
#include "bbob/gallagher21.hpp"
#include "bbob/griewank_rosenbrock.hpp"
#include "bbob/katsuura.hpp"
#include "bbob/linear_slope.hpp"
#include "bbob/lunacek_bi_rastrigin.hpp"
#include "bbob/rastrigin.hpp"
#include "bbob/rastrigin_rotated.hpp"
#include "bbob/rosenbrock.hpp"
#include "bbob/rosenbrock_rotated.hpp"
#include "bbob/schaffers10.hpp"
#include "bbob/schaffers1000.hpp"
#include "bbob/schwefel.hpp"
#include "bbob/sharp_ridge.hpp"
#include "bbob/sphere.hpp"
#include "bbob/step_ellipsoid.hpp"
#include "bbob/weierstrass.hpp"
namespace {
thread_local std::string last_error;
local_bbob::BBOB* create(int fid, int instance, int dimension) {
    if (dimension < 2) throw std::invalid_argument("BBOB requires dimension >= 2");
    if (instance < 1 || instance > 214648) throw std::invalid_argument("instance must be in 1..214648");
    using namespace local_bbob::functions;
    switch (fid) {
        case 1: return new Sphere<>(instance, dimension);
        case 2: return new Ellipsoid<>(instance, dimension);
        case 3: return new Rastrigin<>(instance, dimension);
        case 4: return new BuecheRastrigin<>(instance, dimension);
        case 5: return new LinearSlope<>(instance, dimension);
        case 6: return new AttractiveSector<>(instance, dimension);
        case 7: return new StepEllipsoid<>(instance, dimension);
        case 8: return new Rosenbrock<>(instance, dimension);
        case 9: return new RosenbrockRotated<>(instance, dimension);
        case 10: return new EllipsoidRotated<>(instance, dimension);
        case 11: return new Discus<>(instance, dimension);
        case 12: return new BentCigar<>(instance, dimension);
        case 13: return new SharpRidge<>(instance, dimension);
        case 14: return new DifferentPowers<>(instance, dimension);
        case 15: return new RastriginRotated<>(instance, dimension);
        case 16: return new Weierstrass<>(instance, dimension);
        case 17: return new Schaffers10<>(instance, dimension);
        case 18: return new Schaffers1000<>(instance, dimension);
        case 19: return new GriewankRosenbrock<>(instance, dimension);
        case 20: return new Schwefel<>(instance, dimension);
        case 21: return new Gallagher101<>(instance, dimension);
        case 22: return new Gallagher21<>(instance, dimension);
        case 23: return new Katsuura<>(instance, dimension);
        case 24: return new LunacekBiRastrigin<>(instance, dimension);
        default: throw std::invalid_argument("BBOB function_id must be in 1..24");
    }
}
}
extern "C" {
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

const char* bbob_last_error() { return last_error.c_str(); }
void* bbob_create(int fid, int instance, int dimension) noexcept {
    try { last_error.clear(); return create(fid, instance, dimension); }
    catch (const std::exception& e) { last_error = e.what(); return nullptr; }
    catch (...) { last_error = "unknown native exception"; return nullptr; }
}
void bbob_destroy(void* p) noexcept { delete static_cast<local_bbob::BBOB*>(p); }
double bbob_fopt(void* p) noexcept { return static_cast<local_bbob::BBOB*>(p)->optimum().y; }
void bbob_xopt(void* p, double* result) noexcept {
    const auto& x = static_cast<local_bbob::BBOB*>(p)->optimum().x;
    std::copy(x.begin(), x.end(), result);
}
int bbob_evaluate(void* ptr, const double* points, size_t count, double* values) noexcept {
    try {
        last_error.clear();
        if (!ptr) throw std::invalid_argument("closed BBOB problem");
        auto& problem = *static_cast<local_bbob::BBOB*>(ptr);
        const auto d = static_cast<size_t>(problem.meta_data().n_variables);
        for (size_t i = 0; i < count; ++i)
            values[i] = problem(std::vector<double>(points + i*d, points + (i+1)*d));
        return 0;
    } catch (const std::exception& e) { last_error = e.what(); return -1; }
    catch (...) { last_error = "unknown native exception"; return -1; }
}
}
