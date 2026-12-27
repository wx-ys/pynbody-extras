#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace gravity {
// Optional borrowed columns for particle targets. A row of -1 denotes
// an external target. A positive period requests direct minimum images.
struct ParticleTargets {
    const std::int64_t* source_indices = nullptr;
    const double* softenings = nullptr;
    double box_size = 0.0;
};

struct Vec3 {
    double x = 0.0, y = 0.0, z = 0.0;
    Vec3() = default;
    Vec3(double x_, double y_, double z_) : x(x_), y(y_), z(z_) {}
    double& operator[](int i) { return i == 0 ? x : (i == 1 ? y : z); }
    const double& operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
    Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    Vec3& operator-=(const Vec3& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
};
inline Vec3 operator+(const Vec3& a, const Vec3& b) { return Vec3(a.x+b.x, a.y+b.y, a.z+b.z); }
inline Vec3 operator-(const Vec3& a, const Vec3& b) { return Vec3(a.x-b.x, a.y-b.y, a.z-b.z); }
inline Vec3 operator-(const Vec3& a) { return Vec3(-a.x, -a.y, -a.z); }
inline Vec3 operator*(const Vec3& a, double s) { return Vec3(a.x*s, a.y*s, a.z*s); }
inline double dot3(const Vec3& a, const Vec3& b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
inline double norm2(const Vec3& a) { return dot3(a, a); }

// Read an aligned, native-endian array for the lifetime of the current call.
// Strides are signed element counts, including zero for broadcast columns.
// A packed array of doubles is not an array of constructed Vec3 objects.
class Vec3View {
    const Vec3* vectors_ = nullptr;
    const double* doubles_ = nullptr;
    const float* singles_ = nullptr;
    std::size_t count_;
    std::ptrdiff_t row_ = 3, component_ = 1;

    template<class T>
    Vec3 read(const T* p, std::size_t i) const {
        const auto* row = p + static_cast<std::ptrdiff_t>(i) * row_;
        return {row[0], row[component_], row[2 * component_]};
    }

public:
    Vec3View(const std::vector<Vec3>& v) : vectors_(v.data()), count_(v.size()) {}
    Vec3View(const double* p, std::size_t n, std::ptrdiff_t row = 3, std::ptrdiff_t component = 1)
        : doubles_(p), count_(n), row_(row), component_(component) {}
    Vec3View(const float* p, std::size_t n, std::ptrdiff_t row, std::ptrdiff_t component)
        : singles_(p), count_(n), row_(row), component_(component) {}
    std::size_t size() const { return count_; }
    const double* packed_double() const { return row_ == 3 && component_ == 1 ? doubles_ : nullptr; }
    const float* packed_float() const { return row_ == 3 && component_ == 1 ? singles_ : nullptr; }
    Vec3 operator[](std::size_t i) const {
        if (doubles_) return read(doubles_, i);
        if (singles_) return read(singles_, i);
        return vectors_[i];
    }
};

template<class T>
inline void store_result(T* out, std::size_t i, const T& value) {
    out[i] = value;
}

inline void store_result(double* out, std::size_t i, const Vec3& value) {
    out[3*i] = value.x;
    out[3*i+1] = value.y;
    out[3*i+2] = value.z;
}
} // namespace gravity
