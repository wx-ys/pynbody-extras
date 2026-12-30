#pragma once
// Shared factorial-scaled multi-indices, in the existing native moment and
// potential derivative order. Compact moments store a prefix of this basis.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <type_traits>
#include "gravity/vec3.hpp"

namespace gravity::cartesian {

using Coefficients = std::array<double, 56>;

struct Power {
    int x, y, z;
    constexpr int degree() const { return x+y+z; }
};

inline constexpr Power powers[56] = {
    {0,0,0},
    {1,0,0}, {0,1,0}, {0,0,1},
    {2,0,0}, {0,2,0}, {0,0,2}, {1,1,0}, {1,0,1}, {0,1,1},
    {3,0,0}, {0,3,0}, {0,0,3}, {2,1,0}, {2,0,1}, {1,2,0}, {1,0,2}, {0,2,1},
    {0,1,2}, {1,1,1},
    {4,0,0}, {0,4,0}, {0,0,4}, {3,1,0}, {3,0,1}, {1,3,0}, {1,0,3}, {0,3,1},
    {0,1,3}, {2,2,0}, {2,0,2}, {0,2,2}, {2,1,1}, {1,2,1}, {1,1,2},
    {5,0,0}, {0,5,0}, {0,0,5}, {4,1,0}, {4,0,1}, {1,4,0}, {1,0,4}, {0,4,1},
    {0,1,4}, {3,2,0}, {3,0,2}, {2,3,0}, {2,0,3}, {0,3,2}, {0,2,3}, {2,2,1},
    {2,1,2}, {1,2,2}, {3,1,1}, {1,3,1}, {1,1,3},
};

constexpr int count(int p) { return (p+1)*(p+2)*(p+3)/6; }
inline constexpr double factorial[6] = {1.,1.,2.,6.,24.,120.};

struct Basis {
    int index[6][6][6]{};
    unsigned char sum[56][56]{};
    constexpr Basis() {
        for (int i = 0; i < 56; ++i) {
            const auto a = powers[i];
            index[a.x][a.y][a.z] = i;
        }
        for (int i = 0; i < 56; ++i) {
            const auto a = powers[i];
            for (int j = 0; j < count(5-a.degree()); ++j) {
                const auto b = powers[j];
                sum[i][j] = static_cast<unsigned char>(index[a.x+b.x][a.y+b.y][a.z+b.z]);
            }
        }
    }
};

inline constexpr Basis basis{};

template<class Payload>
inline Coefficients pack(const Payload& values) {
    static_assert(std::is_trivially_copyable_v<Payload> && std::is_standard_layout_v<Payload>);
    static_assert(sizeof(Payload) <= sizeof(Coefficients));
    Coefficients result{};
    std::memcpy(result.data(), &values, sizeof(Payload));
    return result;
}

// x^a / a! for L2L and L2P. M2M retains the historical pow rounding.
inline Coefficients monomials(Vec3 x, int order) {
    Coefficients out{};
    out[0] = 1;
    for (int i = 1; i < count(order); ++i) {
        const auto a = powers[i];
        if (a.x) out[i] = out[basis.index[a.x-1][a.y][a.z]]*x.x/a.x;
        else if (a.y) out[i] = out[basis.index[0][a.y-1][a.z]]*x.y/a.y;
        else out[i] = out[basis.index[0][0][a.z-1]]*x.z/a.z;
    }
    return out;
}

} // namespace gravity::cartesian
