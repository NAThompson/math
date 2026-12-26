// develop in orange, this branch in blue.  Build against the branch:
//   c++ -std=c++17 -O2 -ffp-contract=fast -I<branch>/include -I<boost> plot.cpp libdevelop.dylib -o plot
#include <boost/multiprecision/cpp_bin_float.hpp>
#include <boost/math/special_functions/beta.hpp>
#include <boost/math/tools/ulps_plot.hpp>
#include <cmath>

using Real = boost::multiprecision::cpp_bin_float_50;
using boost::math::beta;
extern "C" double dev_beta(double, double, double);

template <class Ref, class Dev, class Branch>
void plot(const char* file, const char* title, double lo, double hi, Ref ref, Dev dev, Branch branch)
{
   boost::math::tools::ulps_plot<Ref, Real, double> p(ref, lo, hi, 10000, false);
   p.clip(1e9).width(1100).title(title).background_color("black");
   p.add_fn(dev, "orange");
   p.add_fn(branch, "steelblue");
   p.write(file);
}

int main()
{
   // b is rounded to double before the reference is evaluated:
   auto b = [](double t) { return std::pow(10., t); };
   plot("beta_large_b.svg", "beta(2.5, b, 1/b) against log10(b)", 1, 8,
      [=](Real t) { const double c = b(double(t)); return Real(beta(Real(2.5), Real(c), Real(1 / c))); },
      [=](double t) { return dev_beta(2.5, b(t), 1 / b(t)); },
      [=](double t) { return beta(2.5, b(t), 1 / b(t)); });
   plot("beta_moderate.svg", "beta(7.3, 41.6, x)", .001, .999,
      [](Real x) { return Real(beta(Real(7.3), Real(41.6), Real(double(x)))); },
      [](double x) { return dev_beta(7.3, 41.6, x); },
      [](double x) { return beta(7.3, 41.6, x); });
}
