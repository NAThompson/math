// This branch. f is 'j' for sph_bessel, 'J' for cyl_bessel_j, 'Y' for cyl_neumann.
#include <boost/math/special_functions/bessel.hpp>
#include <boost/math/tools/ulps_heatmap.hpp>
#include <boost/math/tools/ulps_plot.hpp>
#include <boost/multiprecision/cpp_bin_float.hpp>
#include <fstream>
#include <iostream>
#include <string>
template <int D> using big = boost::multiprecision::number<boost::multiprecision::cpp_bin_float<D>, boost::multiprecision::et_off>;
using P = boost::math::policies::policy<boost::math::policies::promote_float<false>, boost::math::policies::promote_double<false>>;
double dev(char f, int n, double x); float dev(char f, int n, float x);
template <class T> T now(char f, int n, T x) { return f == 'j' ? boost::math::sph_bessel(unsigned(n), x, P()) : f == 'J' ? boost::math::cyl_bessel_j(n, x, P()) : boost::math::cyl_neumann(n, x, P()); }
template <class mp> mp ref(char f, int n, mp const& x)
{
   if(f == 'J') return boost::math::cyl_bessel_j(n, x);
   if(f == 'Y') return boost::math::cyl_neumann(n, x);
   mp a = cos(x)/x, b = sin(x)/x;   // DLMF 10.49.3 and 10.51.1
   if(x < n)   // downwards, where upwards is unstable
   {
      mp p = 0, c = 1, r = 0;
      for(int k = n + 150; k >= 0; --k) { if(k == n) r = c; mp q = (2*k + 1)/x*c - p; p = c; c = q; }
      return abs(a) > abs(b) ? r/c*a : r/p*b;
   }
   for(int k = 0; k < n; ++k) { mp c = (2*k + 1)/x*b - a; a = b; b = c; }
   return b;
}
// The sums of summary(), one per function, as " | sum of |ulps|: develop -> this branch":
std::string sums(std::string const& s, std::string const& key, std::string const& what)
{
   std::string out; char buf[32];
   for(std::size_t i = s.find(" " + key + "="); i != std::string::npos; i = s.find(" " + key + "=", i + 1))
   {
      std::snprintf(buf, sizeof buf, "%.3g", std::stod(s.substr(i + key.size() + 2)));
      out += (out.empty() ? ". Sum of " + what + ": " : " &#8594; ") + buf;
   }
   return out;
}
std::string name(char f) { return f == 'j' ? "sph_bessel" : f == 'J' ? "cyl_bessel_j" : "cyl_neumann"; }

template <class T, class mp> void line(std::string out, char f, int n, double a, double b, double clip, int samples, bool log_x)
{
   auto r = [=](mp const& x) { return ref(f, n, x); };
   boost::math::tools::ulps_plot<decltype(r), mp, T> p(r, T(a), T(b), samples, false, 42, log_x, 3);
   p.clip(clip).width(1000).background_color("black").font_color("white");
   if(log_x) p.ulp_envelope(false);
   p.add_fn([=](T x) { return dev(f, n, x); }, "orange");
   p.add_fn([=](T x) { return now(f, n, x); }, "steelblue");
   auto sum = [&, u = p.summary()](bool last) mutable { std::size_t i = last ? u.rfind(" sum_ulps=") : u.find(" sum_ulps="); return std::to_string(std::lround(std::stod(u.substr(i + 10)))); };
   p.title(name(f) + "(" + std::to_string(n) + ", x), " + (sizeof(T) == 4 ? "float" : "double") + ": sum of |ulps| " + sum(false) + " (orange, develop), " + sum(true) + " (blue)");
   p.write("out/" + out + ".svg"); std::cout << "== " << out << "\n" << p.summary();
}
// Order n fills the band [n, n + 1):
template <class T, class mp> void orders(std::string out, char f, double a, double b, double n_max, std::size_t rows)
{
   auto r = [=](mp const& x, mp const& y) { return ref(f, static_cast<int>(y), x); };
   boost::math::tools::ulps_heatmap<decltype(r), mp, T> h(r, T(a), T(b), T(0), T(n_max), 800, rows, true, false, 8);
   h.add_fn([=](T x, T y) { return dev(f, static_cast<int>(y), x); }, "develop").add_fn([=](T x, T y) { return now(f, static_cast<int>(y), x); }, "this branch")
    .x_label("x").y_label("n").log_scale(true);
   std::string t = name(f) + "(n, x), " + (sizeof(T) == 4 ? "float, no promotion" : "double"), u = h.summary();
   h.title(t + sums(u, "sum_ulps", "|ulps|")).write_ulps("out/" + out + ".svg");
   h.title(t + sums(u, "sum_ulps_over_envelope", "|ulps|/envelope")).write_ulps_envelope("out/" + out + "_envelope.svg"); std::cout << "== " << out << "\n" << h.summary();
}
// Zero number m fills the band [m, m + 1); the abscissa is the double nearest to zero(m) + d:
template <class mp> void zeros(std::string out, char f, int n, int m0, int m1)
{
   std::vector<double> z(m1 + 2);
   for(int m = m0; m <= m1 + 1; ++m) z[m] = f == 'Y' ? boost::math::cyl_neumann_zero(double(n), m) : boost::math::cyl_bessel_j_zero(f == 'j' ? n + 0.5 : double(n), m);
   auto at = [=](double d, double y) { return z[static_cast<int>(y)] + d; };
   auto r = [=](mp const& d, mp const& y) { return ref(f, n, mp(at(static_cast<double>(d), static_cast<double>(y)))); };
   boost::math::tools::ulps_heatmap<decltype(r), mp, double> h(r, 1e-13, 1.0, double(m0), double(m1), 500, 2*(m1 - m0), true, false, 8);
   h.add_fn([=](double d, double y) { return dev(f, n, at(d, y)); }, "develop").add_fn([=](double d, double y) { return now(f, n, at(d, y)); }, "this branch")
    .x_label("distance from the zero").y_label("number of the zero").log_scale(true);
   h.title(name(f) + "(" + std::to_string(n) + ", x), double, near its zeros" + sums(h.summary(), "sum_ulps", "|ulps|"));
   h.write_ulps("out/" + out + ".svg"); std::cout << "== " << out << "\n" << h.summary();
}
int main(int, char** v)
{
   std::string k = v[1]; using B50 = big<50>; using B100 = big<100>; using B60 = big<60>; 
   if(k == "check_ref") { double w = 0; for(int n = 1; n < 128; n += 3) for(double x = 0.5; x < 200; x *= 1.37) { big<900> X(x), c = cos(X)/X, d = sin(X)/X; for(int i = 0; i < n; ++i) { big<900> e = (2*i + 1)/X*d - c; c = d; d = e; } w = (std::max)(w, double(abs(ref('j', n, B60(x))/B60(d) - 1))); } std::cout << "largest relative error of the reference: " << w << "\n"; }
   if(k == "sph_orders") orders<double, B60>(k, 'j', 0.5, 1e5, 128, 512);
   if(k == "sph_orders_float") orders<float, B100>(k, 'j', 0.5, 1e3, 16, 320);
   if(k == "J_orders") orders<double, B50>(k, 'J', 1, 1e5, 20, 200);
   if(k == "Y_orders") orders<double, B50>(k, 'Y', 1, 1e5, 20, 200);
   if(k == "J0_zeros") zeros<B50>(k, 'J', 0, 3, 203);
   if(k == "J1_zeros") zeros<B50>(k, 'J', 1, 3, 203);
   if(k == "Y0_zeros") zeros<B50>(k, 'Y', 0, 4, 204);
   if(k == "Y1_zeros") zeros<B50>(k, 'Y', 1, 3, 203);
   if(k == "sph1_zeros") zeros<B100>(k, 'j', 1, 1, 201);
   if(k == "sph2_zeros") zeros<B100>(k, 'j', 2, 1, 201);
   if(k == "J0") line<double, B50>(k, 'J', 0, 8, 60, 20, 10000, false);
   if(k == "J1") line<double, B50>(k, 'J', 1, 8, 60, 20, 10000, false);
   if(k == "Y0") line<double, B50>(k, 'Y', 0, 8, 60, 20, 10000, false);
   if(k == "Y1") line<double, B50>(k, 'Y', 1, 8, 60, 20, 10000, false);
   if(k == "Y1_float") line<float, B50>(k, 'Y', 1, 8, 60, 20, 10000, false);
   if(k == "Y1_large") line<double, B50>(k, 'Y', 1, 8, 1e6, 20, 10000, true);
   if(k == "Y1_zero") { double z = 357.35511497310137, h = 100*(std::nextafter(z, 1e9) - z); line<double, B50>(k, 'Y', 1, z - h, z + h, 1e5, 2000, false); }
   if(k == "sph1") line<double, B100>(k, 'j', 1, 1, 30, 20, 15000, false);
   if(k == "sph2") line<double, B100>(k, 'j', 2, 1, 30, 20, 15000, false);
   if(k == "sph10") line<double, B100>(k, 'j', 10, 1, 60, 20, 15000, false);
   if(k == "sph2_float") line<float, B100>(k, 'j', 2, 1, 30, 20, 15000, false);
   if(k == "sph1_large") line<double, B100>(k, 'j', 1, 8, 1e11, 20, 15000, true);
}
