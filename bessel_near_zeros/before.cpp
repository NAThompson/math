// develop headers, -DBOOST_MATH_NAMESPACE_COMPONENTS=before
#include <boost/math/special_functions/bessel.hpp>
using P = before::policies::policy<before::policies::promote_float<false>, before::policies::promote_double<false>>;
double dev(char f, int n, double x) { return f == 'j' ? before::sph_bessel(unsigned(n), x, P()) : f == 'J' ? before::cyl_bessel_j(n, x, P()) : before::cyl_neumann(n, x, P()); }
float dev(char f, int n, float x) { return f == 'j' ? before::sph_bessel(unsigned(n), x, P()) : f == 'J' ? before::cyl_bessel_j(n, x, P()) : before::cyl_neumann(n, x, P()); }
