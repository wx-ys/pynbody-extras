#include "gravity/multipole/moment.hpp"
#include "gravity/multipole/basis.hpp"
#include "gravity/vec3.hpp"
#include <cmath>
#include <cstddef>
#include <utility>

namespace gravity {

MultipoleMoment MultipoleMoment::zero() {
    return MultipoleMoment{};
}

MultipoleMoment MultipoleMoment::from_points(const std::vector<Vec3>& positions,
                                             const double* masses,
                                             const std::vector<size_t>& indices,
                                             const Vec3& center,
                                             unsigned char order) {
    MultipoleMoment m{};  // zero-init all 56 fields
    if (indices.empty()) {
        return m;
    }

    unsigned char o = (order < 5) ? order : 5;

    for (size_t pi : indices) {
        const Vec3& p = positions[pi];
        double mass = (masses != nullptr) ? masses[pi] : 1.0;
        double x = p.x - center.x;
        double y = p.y - center.y;
        double z = p.z - center.z;

        double x2 = x * x, x3 = x2 * x, x4 = x3 * x, x5 = x4 * x;
        double y2 = y * y, y3 = y2 * y, y4 = y3 * y, y5 = y4 * y;
        double z2 = z * z, z3 = z2 * z, z4 = z3 * z, z5 = z4 * z;

        m.m000 += mass;

        if (o >= 1) {
            m.m100 += mass * x;
            m.m010 += mass * y;
            m.m001 += mass * z;
        }
        if (o >= 2) {
            m.m200 += 0.5 * mass * x2;
            m.m020 += 0.5 * mass * y2;
            m.m002 += 0.5 * mass * z2;
            m.m110 += mass * x * y;
            m.m101 += mass * x * z;
            m.m011 += mass * y * z;
        }
        if (o >= 3) {
            m.m300 += (1.0 / 6.0) * mass * x3;
            m.m030 += (1.0 / 6.0) * mass * y3;
            m.m003 += (1.0 / 6.0) * mass * z3;
            m.m210 += 0.5 * mass * x2 * y;
            m.m201 += 0.5 * mass * x2 * z;
            m.m120 += 0.5 * mass * y2 * x;
            m.m102 += 0.5 * mass * x * z2;
            m.m021 += 0.5 * mass * y2 * z;
            m.m012 += 0.5 * mass * y * z2;
            m.m111 += mass * x * y * z;
        }
        if (o >= 4) {
            m.m400 += (1.0 / 24.0) * mass * x4;
            m.m040 += (1.0 / 24.0) * mass * y4;
            m.m004 += (1.0 / 24.0) * mass * z4;
            m.m310 += (1.0 / 6.0) * mass * x3 * y;
            m.m301 += (1.0 / 6.0) * mass * x3 * z;
            m.m130 += (1.0 / 6.0) * mass * y3 * x;
            m.m103 += (1.0 / 6.0) * mass * x * z3;
            m.m031 += (1.0 / 6.0) * mass * y3 * z;
            m.m013 += (1.0 / 6.0) * mass * y * z3;
            m.m220 += 0.25 * mass * x2 * y2;
            m.m202 += 0.25 * mass * x2 * z2;
            m.m022 += 0.25 * mass * y2 * z2;
            m.m211 += 0.5 * mass * x2 * y * z;
            m.m121 += 0.5 * mass * y2 * x * z;
            m.m112 += 0.5 * mass * z2 * x * y;
        }
        if (o >= 5) {
            m.m500 += (1.0 / 120.0) * mass * x5;
            m.m050 += (1.0 / 120.0) * mass * y5;
            m.m005 += (1.0 / 120.0) * mass * z5;
            m.m410 += (1.0 / 24.0) * mass * x4 * y;
            m.m401 += (1.0 / 24.0) * mass * x4 * z;
            m.m140 += (1.0 / 24.0) * mass * y4 * x;
            m.m104 += (1.0 / 24.0) * mass * z4 * x;
            m.m041 += (1.0 / 24.0) * mass * y4 * z;
            m.m014 += (1.0 / 24.0) * mass * z4 * y;
            m.m320 += (1.0 / 12.0) * mass * x3 * y2;
            m.m302 += (1.0 / 12.0) * mass * x3 * z2;
            m.m230 += (1.0 / 12.0) * mass * x2 * y3;
            m.m203 += (1.0 / 12.0) * mass * x2 * z3;
            m.m032 += (1.0 / 12.0) * mass * y3 * z2;
            m.m023 += (1.0 / 12.0) * mass * y2 * z3;
            m.m221 += 0.25 * mass * x2 * y2 * z;
            m.m212 += 0.25 * mass * x2 * z2 * y;
            m.m122 += 0.25 * mass * y2 * z2 * x;
            m.m311 += (1.0 / 6.0) * mass * x3 * y * z;
            m.m131 += (1.0 / 6.0) * mass * y3 * x * z;
            m.m113 += (1.0 / 6.0) * mass * z3 * x * y;
        }
    }

    return m;
}

void MultipoleMoment::add_assign(const MultipoleMoment& o) {
    m000 += o.m000;
    m100 += o.m100;
    m010 += o.m010;
    m001 += o.m001;
    m200 += o.m200;
    m020 += o.m020;
    m002 += o.m002;
    m110 += o.m110;
    m101 += o.m101;
    m011 += o.m011;
    m300 += o.m300;
    m030 += o.m030;
    m003 += o.m003;
    m210 += o.m210;
    m201 += o.m201;
    m120 += o.m120;
    m102 += o.m102;
    m021 += o.m021;
    m012 += o.m012;
    m111 += o.m111;
    m400 += o.m400;
    m040 += o.m040;
    m004 += o.m004;
    m310 += o.m310;
    m301 += o.m301;
    m130 += o.m130;
    m103 += o.m103;
    m031 += o.m031;
    m013 += o.m013;
    m220 += o.m220;
    m202 += o.m202;
    m022 += o.m022;
    m211 += o.m211;
    m121 += o.m121;
    m112 += o.m112;
    m500 += o.m500;
    m050 += o.m050;
    m005 += o.m005;
    m410 += o.m410;
    m401 += o.m401;
    m140 += o.m140;
    m104 += o.m104;
    m041 += o.m041;
    m014 += o.m014;
    m320 += o.m320;
    m302 += o.m302;
    m230 += o.m230;
    m203 += o.m203;
    m032 += o.m032;
    m023 += o.m023;
    m221 += o.m221;
    m212 += o.m212;
    m122 += o.m122;
    m311 += o.m311;
    m131 += o.m131;
    m113 += o.m113;
}

template<class Moment>
static MultipoleMoments compact(const std::vector<MultipoleMoment>& full) {
    return std::vector<Moment>(full.begin(), full.end());
}

MultipoleMoments multipole_moments_from_full(std::vector<MultipoleMoment> full, unsigned char order) {
    switch (order) {
        case 0:
        case 1: return compact<Moment0>(full);
        case 2: return compact<Moment2>(full);
        case 3: return compact<Moment3>(full);
        case 4: return compact<Moment4>(full);
        default: return MultipoleMoments(std::move(full));
    }
}

// ===========================================================================
// translate_multipole — M2M operator
// ===========================================================================

MultipoleMoment translate_multipole(const MultipoleMoment& child, const Vec3& shift, unsigned char order) {
    using namespace cartesian;
    static_assert(sizeof(MultipoleMoment) == sizeof(Coefficients));
    const int degree = std::min<int>(order,5);
    const auto input = pack(child);
    Coefficients translated{}, weights{};
    // The same translation monomial enters many terms. Evaluate the powers
    // only once per edge. Keep the original product and summation order.
    double xyz[3][6];
    for (int d = 0; d < 3; ++d) {
        xyz[d][0] = 1.0;
        for (int i = 1; i <= degree; ++i) xyz[d][i] = std::pow(shift[d], i);
    }
    for (int b = 0; b < count(degree); ++b) {
        const auto t = powers[b];
        const double sign = t.degree()%2 == 0 ? 1.0 : -1.0;
        const double product = xyz[0][t.x]*xyz[1][t.y]*xyz[2][t.z];
        weights[b] = sign*product/(factorial[t.x]*factorial[t.y]*factorial[t.z]);
    }
    for (int b = 0; b < count(degree); ++b) {
        const auto t = powers[b];
        double sum = 0;
        for (int i = 0; i <= t.x; ++i)
            for (int j = 0; j <= t.y; ++j)
                for (int k = 0; k <= t.z; ++k) {
                    const double base = input[basis.index[i][j][k]];
                    if (base != 0.0) sum += weights[basis.index[t.x-i][t.y-j][t.z-k]]*base;
                }
        translated[b] = sum;
    }
    MultipoleMoment out;
    std::memcpy(&out, translated.data(), sizeof(out));
    return out;
}

} // namespace gravity
