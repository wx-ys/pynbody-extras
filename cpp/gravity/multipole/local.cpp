#include "gravity/multipole/local.hpp"
#include "gravity/multipole/derivatives.hpp"
#include "gravity/periodic.hpp"
#include <stdexcept>
#include <utility>

namespace gravity::cartesian {
namespace {

// (T_u D)_b = sum_a u_a D_(a+b), |a+b| <= p.
// Truncating the *total* degree identically in both directions gives
// equal and opposite accepted cell forces for a symmetric interaction.
// Compile the short dot products with constant indices, so the inner
// loop has no address lookups. A comma fold preserves the original
// summation order within each row. The largest dot product has 56 terms.
template<size_t B, size_t... A>
inline double row(const Coefficients& u, const Local& d, std::index_sequence<A...>) {
    double value = 0;
    ((value += u[A]*d[basis.sum[B][A]]), ...);
    return value;
}

enum class Map { Cell, M2P, Sample };

template<int P, Map Kind, size_t... B>
inline void contract(Local& out, const Coefficients& u, const Local& d, std::index_sequence<B...>) {
    // M2P drops degree P sources for the potential so its force uses
    // exactly the same moments. All derivative rows are unaffected.
    ((out[B] += row<B>(u,d,std::make_index_sequence<
        count(P-powers[B].degree()-(Kind == Map::M2P && B == 0 ? 1 : 0))>{})), ...);
}

template<int P, Map Kind>
inline void translate(Local& out, const Coefficients& u, const Local& d, bool tidal) {
    if constexpr (Kind == Map::Cell)
        contract<P,Kind>(out,u,d,std::make_index_sequence<count(P)>{});
    else if (tidal)
        contract<P,Kind>(out,u,d,std::make_index_sequence<count(2)>{});
    else
        contract<P,Kind>(out,u,d,std::make_index_sequence<count(1)>{});
}

template<Map Kind>
inline void translate(Local& out, const Coefficients& u, const Local& d, int order, bool tidal = false) {
    switch (order) {
        case 2: return translate<2,Kind>(out,u,d,tidal);
        case 3: return translate<3,Kind>(out,u,d,tidal);
        case 4: return translate<4,Kind>(out,u,d,tidal);
        case 5: return translate<5,Kind>(out,u,d,tidal);
        default: throw std::invalid_argument("Local expansion requires degree 2 to 5");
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
              double h2, double alpha, int order, Receiver receiver, bool tidal) {
    const auto m = signed_moment(sources,node,order);
    const auto d = derivatives(displacement,h2,alpha,order);
    switch (receiver) {
        case Receiver::Cell: return translate<Map::Cell>(sink,m,d,order);
        case Receiver::Centre: return translate<Map::Sample>(sink,m,d,order,tidal);
        case Receiver::TreePoint: return translate<Map::M2P>(sink,m,d,order,tidal);
    }
}

void descend(Local& child, const Local& parent, Vec3 offset, int order) {
    translate<Map::Cell>(child,monomials(offset,order),parent,order);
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
    translate<Map::Sample>(point,monomials(offset,order),local,order,tidal);
    add_point(value,point,tidal);
}

} // namespace gravity::cartesian
