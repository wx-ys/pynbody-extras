#include "gravity/multipole/local.hpp"
#include "gravity/multipole/derivatives.hpp"
#include "gravity/periodic.hpp"

namespace gravity::cartesian {
namespace {

// (T_u D)_b = sum_a u_a D_(a+b), |a+b| <= p.
// Truncating the *total* degree identically in both directions gives
// equal and opposite accepted cell forces for a symmetric interaction.
inline void contract(Local& out, const Coefficients& u, const Local& d,
                     int order, int input_order, int output_order) {
    for (int b = 0; b < count(output_order); ++b) {
        const int n = count(std::min(input_order, order-powers[b].degree()));
        double sum = 0;
        for (int a = 0; a < n; ++a) sum += u[a]*d[basis.sum[b][a]];
        out[b] += sum;
    }
}

inline Coefficients derivatives(Vec3 x, double h2, double alpha, int p) {
    static_assert(sizeof(PotentialDerivatives) == sizeof(Coefficients));
    if (alpha == 0)
        return pack(PotentialDerivatives::new_derivatives(x.x,x.y,x.z,h2,p));
    double d[6]{};
    screened_derivatives(norm2(x)+h2,alpha,p,d);
    return pack(PotentialDerivatives::from_radial(x.x,x.y,x.z,d,p));
}

inline Coefficients signed_moment(const Octree& tree, size_t node, int p) {
    if (!tree.multipoles) return {tree.bh_payload()[node].mass};
    auto m = std::visit([&](const auto& moments) {
        using Moment = typename std::decay_t<decltype(moments)>::value_type;
        static_assert(sizeof(Moment) == count(Moment::max_order)*sizeof(double));
        return pack(moments[node]);
    }, *tree.multipoles);
    for (int degree = 1; degree <= p; degree += 2)
        for (int i = count(degree-1); i < count(degree); ++i) m[i] = -m[i];
    return m;
}

} // namespace

void interact(Local& sink, const Octree& sources, size_t node, Vec3 displacement,
              double h2, double alpha, int order, bool point, bool tidal) {
    const auto m = signed_moment(sources,node,order);
    const auto d = derivatives(displacement,h2,alpha,order);
    // For a moving point centre use the same source moments for potential
    // and acceleration. For a cell translate the entire degree-p polynomial.
    const int source_order = point ? order - 1 : order;
    const int target_order = point ? (tidal ? 2 : 1) : order;
    contract(sink,m,d,order,source_order,target_order);
}

void descend(Local& child, const Local& parent, Vec3 offset, int order) {
    contract(child,monomials(offset,order),parent,order,order,order);
}

void add_point(Field& value, const Local& d, bool tidal) {
    value.phi -= d[0];
    value.acc += Vec3{d[1],d[2],d[3]};
    if (tidal) {
        constexpr int indices[] = {4,7,8,5,9,6};
        for (int j = 0; j < 6; ++j) value.tensor[j] += d[indices[j]];
    }
}

void evaluate(Field& value, const Local& local, Vec3 offset, int order, bool tidal) {
    Local point{};
    contract(point,monomials(offset,order),local,order,order,tidal ? 2 : 1);
    add_point(value,point,tidal);
}

} // namespace gravity::cartesian
