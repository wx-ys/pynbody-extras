#include "measurements/kernels.hpp"

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

namespace measurements {
namespace {

using Array = py::array_t<double, 0>;
using Index = std::array<py::ssize_t, 3>;
using Point = std::array<double, 3>;
constexpr double missing = std::numeric_limits<double>::quiet_NaN();

bool readable(const py::array& a) {
    return a.attr("flags").attr("aligned").cast<bool>() && a.dtype().attr("isnative").cast<bool>();
}

// A conservative byte span includes gaps in a strided view. The adapter's
// output vectors are always independent of every input, including the edges.
struct Span {
    std::uintptr_t begin, end;

    explicit Span(const py::array& a) : begin(reinterpret_cast<std::uintptr_t>(a.data())), end(begin) {
        if (!a.size()) return;
        end += a.itemsize();
        for (py::ssize_t d = 0; d < a.ndim(); ++d) {
            const auto extent = static_cast<std::uintptr_t>(a.shape(d) - 1);
            if (a.strides(d) < 0) begin -= extent * (0 - static_cast<std::uintptr_t>(a.strides(d)));
            else end += extent * static_cast<std::uintptr_t>(a.strides(d));
        }
    }

    bool overlaps(const Span& other) const {
        return std::max(begin, other.begin) < std::min(end, other.end);
    }
};

// Borrow mixed float32/float64 fields independently, including reversed
// views. Only the cells actually traversed are promoted to double.
struct Field {
    const char* origin;
    Index stride;
    bool single;

    explicit Field(const py::array& a)
        : origin(static_cast<const char*>(a.data())),
          stride{a.strides(0), a.strides(1), a.strides(2)}, single(a.itemsize() == sizeof(float)) {}

    double operator()(const Index& cell) const {
        const auto* p = origin + cell[0] * stride[0] + cell[1] * stride[1] + cell[2] * stride[2];
        return single ? static_cast<double>(*reinterpret_cast<const float*>(p))
                      : *reinterpret_cast<const double*>(p);
    }
};

// NumPy computes the product and addition separately. An FMA here could
// shift a face hit into its neighbour, especially in a translated grid.
double offset(double x, double t, double step) {
    const volatile double displacement = t * step;
    return x + displacement;
}

struct Axis {
    const double* edge;
    py::ssize_t stride, count;
    bool rightmost;

    double at(py::ssize_t i) const { return edge[i * stride]; }

    bool crossings(double a, double b, bool periodic, std::vector<double>& cuts) const {
        if (a == b) return true;
        double first = 0, last = 0;
        const double width = at(count) - at(0);
        if (periodic) {
            first = std::floor((std::min(a, b) - at(0)) / width);
            last = std::floor((std::max(a, b) - at(0)) / width);
            // Tile indices must be exact and incrementable in double.
            if (!(first > -0x1p53 && last < 0x1p53)) return false;
        }
        for (double tile = first; tile <= last; ++tile) {
            // Each repeated right face is the next tile's left face.
            for (py::ssize_t k = 0; k < count + !periodic; ++k) {
                const double face = periodic ? offset(at(k), tile, width) : at(k);
                const double t = (face - a) / (b - a);
                if (t > 0 && t < 1) cuts.push_back(t);
            }
        }
        return true;
    }

    py::ssize_t locate(double x, bool periodic) const {
        if (periodic) {
            const double width = at(count) - at(0);
            const double remainder = std::fmod(x - at(0), width);
            x = at(0) + (remainder < 0 ? remainder + width : remainder);
        } else if (x < at(0) || x > at(count) || (!rightmost && x == at(count))) {
            return -1;
        }
        // searchsorted(side="right"), clipping the last face to the last cell.
        py::ssize_t lo = 0, hi = count;
        while (hi - lo > 1) {
            const auto mid = lo + (hi - lo) / 2;
            if (x < at(mid)) hi = mid;
            else lo = mid;
        }
        return lo;
    }
};

// Compensated sums keep long paths and small weighted residuals accurate.
struct Sum {
    double value = 0, correction = 0;
    void add(double x) {
        const double s = value + x;
        correction += std::abs(value) >= std::abs(x) ? (value - s) + x : (x - s) + value;
        value = s;
    }
    double total() const { return value + correction; }
};

struct Sample {
    double value, weight;
};

struct Maps {
    double *geometric, *valid, *coverage, *integral, *mean, *variance, *weight, *maximum, *peak;
};

// Both statistics and ordered transfer must see identical face crossings.
// The callback receives each in-bounds cell in near-to-far order.
struct Grid {
    std::array<Axis, 3> axes;
    Index order;
    bool periodic;
    std::vector<double> cuts;

    template<class Visit>
    bool trace(const Point& start, const Point& end, double& distance, Visit visit) {
        Point delta;
        double norm2 = 0;
        for (int i = 0; i < 3; ++i) {
            delta[i] = end[i] - start[i];
            norm2 += delta[i] * delta[i];
        }
        distance = std::sqrt(norm2);
        if (!(distance > 0 && std::isfinite(distance)))
            throw std::invalid_argument("Ray endpoints must be distinct and finite.");

        cuts.assign({0.0, 1.0});
        for (int k = 0; k < 3; ++k) {
            const auto i = order[k];
            if (!axes[k].crossings(start[i], end[i], periodic, cuts)) return false;
        }
        std::sort(cuts.begin(), cuts.end());
        // Match np.diff on the original sorted sequence, including chains
        // of nearly coincident cuts. Always retain the requested endpoint.
        std::size_t kept = 1;
        for (std::size_t i = 1; i < cuts.size(); ++i)
            if (cuts[i] - cuts[i - 1] > 8 * std::numeric_limits<double>::epsilon())
                cuts[kept++] = cuts[i];
        cuts[kept - 1] = 1.0;

        for (std::size_t j = 1; j < kept; ++j) {
            const double mid = (cuts[j - 1] + cuts[j]) / 2;
            Index cell;
            for (int k = 0; k < 3; ++k) {
                const auto i = order[k];
                cell[k] = axes[k].locate(offset(start[i], mid, delta[i]), periodic);
            }
            if (cell[0] < 0 || cell[1] < 0 || cell[2] < 0) continue;
            visit(cell, (cuts[j] - cuts[j - 1]) * distance, mid, cuts[j - 1], cuts[j]);
        }
        return true;
    }
};

struct Projector {
    Grid& grid;
    Field data;
    std::optional<Field> weight;
    double scale;
    Maps out;
    // Reused across the batch, bounded by the longest individual ray.
    std::vector<Sample> samples;
    std::vector<py::ssize_t> replay;

    bool project(py::ssize_t row, const Point& start, const Point& end) {
        samples.clear();
        Sum geometric, valid, integral, total, weighted;
        double abs_integral = 0, abs_weighted = 0;
        double anchor = 0, largest_weight = 0;
        double maximum = missing, peak = missing;
        double distance;
        const auto visit = [&](const Index& cell, double path, double mid, double, double) {
            const double length = path * scale;
            geometric.add(length);
            const double x = data(cell);
            if (!std::isfinite(x)) return;
            valid.add(length);
            integral.add(x * length);
            abs_integral += std::abs(x * length);
            if (std::isnan(maximum) || x > maximum) {
                maximum = x;
                peak = mid * distance * scale;
            }
            const double w = weight ? length * (*weight)(cell) : length;
            if (w > 0 && std::isfinite(w)) {
                if (w > largest_weight) {
                    anchor = x;
                    largest_weight = w;
                }
                total.add(w);
                weighted.add(x * w);
                abs_weighted += std::abs(x * w);
                samples.push_back({x, w});
            }
        };
        if (!grid.trace(start, end, distance, visit)) return false;
        const double mean = samples.empty() ? missing : weighted.total() / total.total();
        // A small spread can be comparable to one ulp of the reported
        // mean. Compute deviations in the frame of a well-supported cell.
        Sum shifted, central;
        for (auto& sample : samples) {
            sample.value -= anchor;
            shifted.add(sample.value * sample.weight);
        }
        const double center = samples.empty() ? 0 : shifted.total() / total.total();
        for (const auto& sample : samples) {
            const double d = sample.value - center;
            central.add((d * d) * sample.weight);
        }
        // On overflow defer to NumPy's reduction order and warning policy.
        if (!std::isfinite(integral.total()) || !std::isfinite(total.total()) ||
            !std::isfinite(weighted.total()) || !std::isfinite(central.total()))
            return false;
        // When cancellation amplifies rounding by more than 1000x, use
        // the original NumPy reduction order for just this ray.
        if (std::abs(integral.total()) < 1e-3 * abs_integral ||
            std::abs(weighted.total()) < 1e-3 * abs_weighted)
            replay.push_back(row);
        out.geometric[row] = geometric.total();
        out.valid[row] = valid.total();
        out.coverage[row] = valid.total() / (distance * scale);
        out.integral[row] = std::isnan(maximum) ? missing : integral.total();
        out.mean[row] = mean;
        out.variance[row] = samples.empty() ? missing : central.total() / total.total();
        out.weight[row] = total.total();
        out.maximum[row] = maximum;
        out.peak[row] = peak;
        return true;
    }
};

std::optional<Grid> checked_grid(
    const std::array<Array, 3>& edges, const Index& order, const std::array<bool, 3>& rightmost,
    bool periodic, const Array& start, const Array& end) {
    auto sorted = order;
    std::sort(sorted.begin(), sorted.end());
    if (sorted != Index{0, 1, 2}) throw py::value_error("Expected an xyz permutation");
    if (start.ndim() != 2 || end.ndim() != 2 || start.shape(1) != 3 || end.shape(1) != 3 ||
        start.shape(0) != end.shape(0))
        throw py::value_error("Expected matching (N,3) ray endpoints");
    if (!readable(start) || !readable(end)) return std::nullopt;
    std::array<Axis, 3> axes;
    for (int k = 0; k < 3; ++k) {
        const auto& e = edges[k];
        if (e.ndim() != 1 || e.size() < 2) throw py::value_error("Expected edge vectors");
        if (!readable(e)) return std::nullopt;
        axes[k] = {e.data(), e.strides(0) / static_cast<py::ssize_t>(sizeof(double)), e.size() - 1, rightmost[k]};
        for (py::ssize_t i = 0; i < e.size(); ++i)
            if (!std::isfinite(axes[k].at(i)) || (i && axes[k].at(i) <= axes[k].at(i - 1)))
                throw py::value_error("Expected finite increasing edges");
    }
    return Grid{axes, order, periodic, {}};
}

std::optional<py::dict> grid_projection(
    const std::array<Array, 3>& edges, const Index& order, const std::array<bool, 3>& rightmost,
    bool periodic, const py::array& data, const std::optional<py::array>& weight,
    const Array& start, const Array& end, double length_scale, const std::optional<py::dict>& output) {
    if (!(length_scale > 0 && std::isfinite(length_scale)))
        throw py::value_error("Expected a positive finite length scale");
    auto grid = checked_grid(edges, order, rightmost, periodic, start, end);
    if (!grid) return std::nullopt;
    const auto& axes = grid->axes;
    for (const auto* field : {&data, weight ? &*weight : nullptr}) {
        if (!field) continue;
        if (field->ndim() != 3 || field->shape(0) != axes[0].count ||
            field->shape(1) != axes[1].count || field->shape(2) != axes[2].count)
            throw py::value_error("Field shape does not match edges");
        if (!readable(*field) || !(Array::check_(*field) || py::array_t<float, 0>::check_(*field)))
            return std::nullopt;
    }
    const auto n = start.shape(0);
    py::dict result;
    std::vector<Span> occupied;
    if (output) {
        occupied.reserve(16);
        for (const auto& edge : edges) occupied.emplace_back(edge);
        occupied.emplace_back(data);
        if (weight) occupied.emplace_back(*weight);
        occupied.emplace_back(start);
        occupied.emplace_back(end);
    }
    auto column = [&](const char* name) {
        if (output) {
            // The Python adapter owns disjoint slices of the final maps.
            // Keep the views alive in result, without a converting cast.
            const py::object item = (*output)[name];
            if (!Array::check_(item)) throw py::value_error("Expected double precision output maps");
            auto view = py::reinterpret_borrow<Array>(item);
            if (view.ndim() != 1 || view.size() != n || !view.writeable() ||
                !(view.flags() & py::array::c_style) || !readable(view))
                throw py::value_error("Expected writable contiguous output vectors of ray count length");
            const Span destination(view);
            for (const auto& prior : occupied)
                if (destination.overlaps(prior))
                    throw py::value_error("Output map buffers must not overlap any input or other output");
            occupied.push_back(destination);
            result[name] = view;
            return view.mutable_data();
        }
        py::array_t<double> values(n);
        result[name] = values;
        return values.mutable_data();
    };
    Maps maps{column("geometric_length"), column("valid_length"), column("coverage"),
              column("integral"), column("mean"), column("variance"), column("weight_integral"),
              column("maximum"), column("peak_depth")};
    Projector projector{*grid, Field(data), std::nullopt, length_scale, maps, {}, {}};
    if (weight) projector.weight.emplace(*weight);
    const auto a = start.unchecked<2>(), b = end.unchecked<2>();
    {
        py::gil_scoped_release release;
        for (py::ssize_t r = 0; r < n; ++r)
            if (!projector.project(r, {a(r, 0), a(r, 1), a(r, 2)}, {b(r, 0), b(r, 1), b(r, 2)}))
                return std::nullopt;
    }
    if (!projector.replay.empty())
        result["_replay"] = py::array_t<py::ssize_t>(projector.replay.size(), projector.replay.data());
    return result;
}

std::optional<py::tuple> grid_segments(
    const std::array<Array, 3>& edges, const Index& order, const std::array<bool, 3>& rightmost,
    bool periodic, const Array& start, const Array& end) {
    auto grid = checked_grid(edges, order, rightmost, periodic, start, end);
    if (!grid) return std::nullopt;
    const auto n = start.shape(0);
    const auto a = start.unchecked<2>(), b = end.unchecked<2>();
    py::array_t<py::ssize_t> offsets(n + 1);
    Array distances(n);
    auto offset = offsets.mutable_unchecked<1>();
    auto distance = distances.mutable_unchecked<1>();
    offset(0) = 0;
    // The hit count is unknown until traversal. Limit scratch to this batch
    // and return independent NumPy arrays for gathering any number of fields.
    std::array<std::vector<py::ssize_t>, 3> indices;
    std::vector<double> lengths;
    const auto visit = [&](const Index& cell, double length, double, double, double) {
        for (int k = 0; k < 3; ++k) indices[k].push_back(cell[k]);
        lengths.push_back(length);
    };
    {
        py::gil_scoped_release release;
        for (py::ssize_t r = 0; r < n; ++r) {
            if (!grid->trace({a(r, 0), a(r, 1), a(r, 2)}, {b(r, 0), b(r, 1), b(r, 2)}, distance(r), visit))
                return std::nullopt;
            offset(r + 1) = static_cast<py::ssize_t>(lengths.size());
        }
    }
    const auto hits = offset(n);
    py::tuple columns(3);
    for (int k = 0; k < 3; ++k) columns[k] = py::array_t<py::ssize_t>(hits, indices[k].data());
    return py::make_tuple(columns, Array(hits, lengths.data()), offsets, distances);
}

// The root has one cell per axis. Grid::trace clips each ray, identifies
// repeated root images, and supplies their exact endpoints. Descend an
// explicit stack so even a deeply refined tree needs no C++ recursion.
struct LeafInterval {
    py::ssize_t node;
    double left, right;
};

using Nodes = py::array_t<py::ssize_t, 0>;

std::optional<py::tuple> leaf_segments(
    const std::array<Array, 3>& edges, bool periodic, const Array& centers,
    const Nodes& first_child, const Nodes& leaf_index, const Array& start, const Array& end) {
    auto grid = checked_grid(edges, {0, 1, 2}, {true, true, true}, periodic, start, end);
    if (!grid) return std::nullopt;
    for (const auto& axis : grid->axes)
        if (axis.count != 1 || !std::isfinite(axis.at(1) - axis.at(0)))
            throw py::value_error("Expected one finite root cell per axis");
    const auto nodes = first_child.size();
    if (nodes < 1 || (nodes - 1) % 8 != 0 || first_child.ndim() != 1 ||
        leaf_index.ndim() != 1 || leaf_index.size() != nodes ||
        centers.ndim() != 2 || centers.shape(0) != nodes || centers.shape(1) != 3)
        throw py::value_error("Expected aligned leaf topology and (N,3) node centers");
    if (!readable(centers) || !readable(first_child) || !readable(leaf_index)) return std::nullopt;
    const auto points = centers.unchecked<2>();
    const auto children = first_child.unchecked<1>(), index = leaf_index.unchecked<1>();
    const auto leaves = nodes - (nodes - 1) / 8;
    const auto n = start.shape(0);
    const auto a = start.unchecked<2>(), b = end.unchecked<2>();
    Nodes offsets(n + 1);
    Array distances(n);
    auto boundaries = offsets.mutable_unchecked<1>();
    auto distance = distances.mutable_unchecked<1>();
    boundaries(0) = 0;
    std::vector<py::ssize_t> ids;
    std::vector<double> lengths;
    std::vector<LeafInterval> pending;
    {
        py::gil_scoped_release release;
        for (py::ssize_t r = 0; r < n; ++r) {
            const Point from{a(r, 0), a(r, 1), a(r, 2)}, to{b(r, 0), b(r, 1), b(r, 2)};
            const Point delta{to[0] - from[0], to[1] - from[1], to[2] - from[2]};
            const auto visit = [&](const Index&, double length, double mid, double enter, double leave) {
                Point origin = from;
                if (periodic) {
                    for (int k = 0; k < 3; ++k) {
                        const auto& axis = grid->axes[k];
                        const double lo = axis.at(0), hi = axis.at(1), width = hi - lo;
                        if (delta[k] == 0) {
                            // Match _wrapped on an axis-parallel box face.
                            const double mod = std::fmod(from[k] - lo, width);
                            origin[k] = lo + (mod < 0 ? mod + width : mod);
                            if (origin[k] == hi) origin[k] = lo;
                        } else {
                            const double x = offset(from[k], enter, delta[k]);
                            const double y = offset(from[k], leave, delta[k]);
                            const double image = std::floor(((x + y) * 0.5 - lo) / width);
                            origin[k] = offset(from[k], -image, width);
                        }
                    }
                }
                // Preserve the scalar leaf tracer's round trip through physical
                // depth and length before splitting at internal midplanes.
                const double depth = mid * distance(r);
                pending.push_back({0, (depth - length * 0.5) / distance(r), (depth + length * 0.5) / distance(r)});
                while (!pending.empty()) {
                    const auto [node, left, right] = pending.back();
                    pending.pop_back();
                    const auto child = children(node);
                    if (child == -1) {
                        const auto id = index(node);
                        if (id < 0 || id >= leaves) throw std::invalid_argument("Invalid leaf index");
                        ids.push_back(id);
                        lengths.push_back((right - left) * distance(r));
                        continue;
                    }
                    // Python validates the entire tree once. Check every
                    // accessed branch here as this binding is callable directly.
                    if (child <= node || child > nodes - 8 || (child - 1) % 8 != 0)
                        throw std::invalid_argument("Invalid leaf child pointer");
                    std::array<double, 5> cuts{left, right, right, right, right};
                    for (int k = 0; k < 3; ++k) {
                        const double center = points(node, k);
                        if (!std::isfinite(center)) throw std::invalid_argument("Invalid leaf split point");
                        if (delta[k] != 0)
                            cuts[k + 1] = std::clamp((center - origin[k]) / delta[k], left, right);
                    }
                    std::sort(cuts.begin() + 1, cuts.end() - 1);
                    // Push far intervals first. Ties choose the high half
                    // along each axis, ordered by xyz bits as in LeafGrid.
                    for (int j = 4; j > 0; --j) {
                        const double l = cuts[j - 1], h = cuts[j];
                        if (h - l <= 8 * std::numeric_limits<double>::epsilon()) continue;
                        const double t = (l + h) * 0.5;
                        int octant = 0;
                        for (int k = 0; k < 3; ++k)
                            octant = 2 * octant + (offset(origin[k], t, delta[k]) >= points(node, k));
                        pending.push_back({child + octant, l, h});
                    }
                }
            };
            if (!grid->trace(from, to, distance(r), visit)) return std::nullopt;
            boundaries(r + 1) = static_cast<py::ssize_t>(ids.size());
        }
    }
    const auto hits = boundaries(n);
    return py::make_tuple(py::make_tuple(Nodes(hits, ids.data())), Array(hits, lengths.data()), offsets, distances);
}

}  // namespace

void register_grid_projection(py::module_& m) {
    m.def("leaf_segments", &leaf_segments,
          "Return ordered adaptive leaf indices, lengths, offsets and ray distances, or None for fallback.",
          py::arg("edges").noconvert(), py::arg("periodic"), py::arg("centers").noconvert(),
          py::arg("first_child").noconvert(), py::arg("leaf_index").noconvert(),
          py::arg("start").noconvert(), py::arg("end").noconvert());
    m.def("grid_segments", &grid_segments,
          "Return ordered Cartesian indices, lengths, ray offsets and distances, or None for NumPy fallback.",
          py::arg("edges").noconvert(), py::arg("order"), py::arg("rightmost"), py::arg("periodic"),
          py::arg("start").noconvert(), py::arg("end").noconvert());
    m.attr("grid_projection_into") = true;
    m.attr("grid_projection_centered_variance") = true;
    m.def("grid_projection", &grid_projection,
          "Reduce batches of finite Cartesian rays, or return None for NumPy fallback.",
          py::arg("edges").noconvert(), py::arg("order"), py::arg("rightmost"), py::arg("periodic"),
          py::arg("data").noconvert(), py::arg("weight").noconvert(),
          py::arg("start").noconvert(), py::arg("end").noconvert(), py::arg("length_scale") = 1.0,
          py::arg("output") = py::none());
}

}  // namespace measurements
