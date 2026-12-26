// develop's beta(a, b, x).  Build against develop:
//   c++ -std=c++17 -O2 -ffp-contract=fast -fvisibility=hidden -shared -I<develop>/include develop.cpp -o libdevelop.dylib
#include <boost/math/special_functions/beta.hpp>
extern "C" __attribute__((visibility("default"))) double dev_beta(double a, double b, double x) { return boost::math::beta(a, b, x); }
