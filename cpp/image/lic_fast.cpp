// Fast LIC on prepared detector fields. Each worker owns an entire streamline.
#include "lic.hpp"

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace lic {
namespace {

using Index = py::ssize_t;
constexpr Index limit = 262144;

void check_texture(Grid g, const Array<double>& noise, const std::string& kernel) {
    if (noise.ndim() != 2 || noise.shape(0) != g.ny || noise.shape(1) != g.nx)
        throw py::value_error("Fast LIC noise must match the vector field.");
    if (kernel != "box" && kernel != "hann")
        throw py::value_error("Expected a box or Hann kernel.");
}

// Each complex sum pairs the weighted intensity with its valid weight.
struct Prefix {
    Point box, cosine, sine;
};

struct Segment {
    Index left, right, offset;
    Index size() const { return right - left + 1; }
};

// Only reachable points are retained. No texture, vector field or pointers to
// the Python inputs survive the call, even when the caller keeps a plan.
struct Geometry {
    Index span;
    std::vector<Segment> lines;
    std::vector<Point> points;
};

Segment trace(const Grid& g, const Point* field, Index seed, Index radius, double step, Point* path) {
    const Point centre(static_cast<double>(seed % g.nx), static_cast<double>(seed / g.nx));
    const Point initial = direction(field[seed]);
    if (initial.real() < 0 || (initial.real() == 0 && initial.imag() < 0)) step = -step;
    path[radius] = centre;
    Index left = radius, right = radius;
    for (int arm : {-1, 1}) {
        Point p = centre, tangent = initial;
        for (Index k = 1; k <= radius; ++k) {
            p = g.advance(field, p, tangent, arm * step);
            if (!valid(p)) break;
            const Index i = radius + arm * k;
            path[i] = p;
            if (arm < 0) left = i;
            else right = i;
        }
    }
    return {left, right, left};
}

struct Hits {
    Index* ids;
    double* values;
    double* weights;
};

void convolve(const Grid& g, const double* noise, Index span, Index steps,
              const Point* basis, const Point* path, Segment line, Prefix* prefix,
              Index stride, Index column, Hits out) {
    const Index left = line.left, right = line.right;
    const auto* points = path + line.offset;
    Prefix sum{};
    for (Index i = left; i <= right; ++i) {
        const double value = g.sample(noise, points[i - left]);
        if (std::isfinite(value)) {
            const Point sample(value, 1);
            sum.box += sample;
            if (basis) {
                sum.cosine += basis[i].real() * sample;
                sum.sine += basis[i].imag() * sample;
            }
        }
        prefix[i] = sum;
    }
    // Emit in sample-major, seed-minor order independent of worker scheduling.
    for (Index i = steps; i <= steps + 2 * span; ++i) {
        const Index row = (i - steps) * stride + column;
        if (i < left || i > right) {
            out.ids[row] = 0;
            out.weights[row] = out.values[row] = 0;
            continue;
        }
        const auto& upper = prefix[std::min(right, i + steps)];
        const Prefix lower = i - steps > left ? prefix[i - steps - 1] : Prefix{};
        Point stats = upper.box - lower.box;
        if (basis) {
            // Hann taper uses cos(a-b) decomposed into two sliding sums.
            stats += basis[i].real() * (upper.cosine - lower.cosine);
            stats += basis[i].imag() * (upper.sine - lower.sine);
        }
        const Point p = points[i - left];
        const double x = std::nearbyint(p.real()), y = std::nearbyint(p.imag());
        out.ids[row] = static_cast<Index>(y) * g.nx + static_cast<Index>(x);
        out.weights[row] = (1 - std::abs(p.real() - x)) * (1 - std::abs(p.imag() - y));
        out.values[row] = stats.imag() > 0 ? (stats.real() / stats.imag()) * out.weights[row] : 0;
    }
}

// Scratch is local to a render, reusable across batches and never part of a plan.
struct Workspace {
    Grid g;
    const double* noise;
    Index steps;
    bool hann;
    std::vector<Point> basis, positions;
    std::vector<Segment> lines;
    std::vector<Prefix> prefix;

    Workspace(Grid grid, const double* data, Index n, bool taper)
        : g(grid), noise(data), steps(n), hann(taper) {}

    void run(const Point* field, const Index* seeds, Index count, Index span, double step,
             Hits out, bool record = false, const Geometry* saved = nullptr) {
        if (!count) return;
        const Index length = 2 * (span + steps) + 1;
        if (hann && static_cast<Index>(basis.size()) < length) {
            const double frequency = std::acos(-1.0) / (steps + 1);
            basis.reserve(length);
            for (Index i = static_cast<Index>(basis.size()); i < length; ++i)
                basis.emplace_back(std::cos(frequency * i), std::sin(frequency * i));
        }
        int workers = 1;
#ifdef _OPENMP
        if (length * count >= 8192)
            workers = static_cast<int>(std::min<Index>(count, omp_get_max_threads()));
#endif
        // Allocate before entering the parallel region. Streaming uses one
        // temporary path per worker. Recording holds at most one dense batch.
        prefix.resize(length * workers);
        if (!saved) positions.resize(length * (record ? count : workers));
        if (record) lines.resize(count);
        const Point* taper = basis.empty() ? nullptr : basis.data();
#ifdef _OPENMP
        #pragma omp parallel for if(workers > 1) num_threads(workers) schedule(static)
#endif
        for (Index i = 0; i < count; ++i) {
            int thread = 0;
#ifdef _OPENMP
            thread = omp_get_thread_num();
#endif
            Segment line;
            const Point* path;
            if (saved) {
                line = saved->lines[i];
                path = saved->points.data();
            } else {
                const Index offset = (record ? i : thread) * length;
                line = trace(g, field, seeds[i], span + steps, step, positions.data() + offset);
                line.offset += offset;
                path = positions.data();
                if (record) lines[i] = line;
            }
            convolve(g, noise, span, steps, taper, path, line, prefix.data() + thread * length, count, i, out);
        }
    }
};

py::tuple fast_batch(Array<Point> field, Array<double> noise, Array<Index> indices,
                     Index span, Index steps, double step, const std::string& kernel) {
    align_input(field);
    align_input(noise);
    align_input(indices);
    const Grid g = grid(field);
    check_texture(g, noise, kernel);
    if (indices.ndim() != 1 || !(step > 0 && step <= 1))
        throw py::value_error("Expected 1-D seed indices and a step in (0, 1].");
    // Match _seed_batches. Check dimensions before multiplying or allocating.
    const Index count = indices.size();
    if (span < 0 || span > 64 || steps < 1 || steps > limit - span || count > limit / (steps + span))
        throw py::value_error("Invalid Fast LIC segment or batch size.");
    const auto* seeds = indices.data();
    const auto* vectors = field.data();
    const auto* texture = noise.data();
    for (Index i = 0; i < count; ++i) {
        if (seeds[i] < 0 || seeds[i] >= field.size() || !valid(vectors[seeds[i]]))
            throw py::value_error("Fast LIC seeds must index finite pixels.");
    }
    const Index rows = 2 * span + 1;
    Array<Index> hit_ids({rows, count});
    Array<double> contributions({rows, count}), hit_weights({rows, count});
    auto* hits = hit_ids.mutable_data();
    auto* values = contributions.mutable_data();
    auto* weights = hit_weights.mutable_data();
    {
        py::gil_scoped_release release;
        Workspace work(g, texture, steps, kernel == "hann");
        work.run(vectors, seeds, count, span, step, {hits, values, weights});
    }
    return py::make_tuple(hit_ids, contributions, hit_weights);
}

struct Detector {
    Workspace work;
    double* output;
    std::vector<double> support, values, weights;
    std::vector<Index> ids;

    Detector(Grid g, const double* noise, Index steps, bool hann, double* dst)
        : work(g, noise, steps, hann), output(dst), support(g.nx * g.ny) {
        std::fill_n(output, support.size(), 0.0);
    }

    void accumulate(Index count, Index span, const Point* field, const Index* seeds,
                    double step, bool record, const Geometry* saved = nullptr) {
        const Index size = count * (2 * span + 1);
        ids.resize(size);
        values.resize(size);
        weights.resize(size);
        work.run(field, seeds, count, span, step, {ids.data(), values.data(), weights.data()}, record, saved);
        // A hit can repeat a pixel. Reduce in exactly the np.add.at order.
        for (Index i = 0; i < size; ++i) {
            output[ids[i]] += values[i];
            support[ids[i]] += weights[i];
        }
    }

    void normalize() {
        for (std::size_t i = 0; i < support.size(); ++i)
            output[i] = support[i] > 0 ? output[i] / support[i] : NAN;
    }
};

struct FastPlan {
    Grid g;
    Index steps, seed_count = 0;
    std::vector<Geometry> batches;
    std::size_t payload = 0;

    FastPlan(Grid grid, Index n) : g(grid), steps(n) {}

    std::size_t nbytes() const {
        return sizeof(FastPlan) + batches.capacity() * sizeof(Geometry) + payload;
    }

    bool retain(const Workspace& work, Index span, std::size_t budget) {
        std::size_t count = 0;
        for (const auto& line : work.lines) count += line.size();
        const auto needed = count * sizeof(Point) + work.lines.size() * sizeof(Segment);
        if (needed > budget - nbytes()) return false;
        batches.emplace_back();
        if (nbytes() > budget - needed) return false;
        auto& batch = batches.back();
        batch.span = span;
        batch.lines = work.lines;
        batch.points.resize(count);
        payload += batch.lines.capacity() * sizeof(Segment) + batch.points.capacity() * sizeof(Point);
        if (nbytes() > budget) return false;
        Index offset = 0;
        for (auto& line : batch.lines) {
            std::copy_n(work.positions.data() + line.offset, line.size(), batch.points.data() + offset);
            line.offset = offset;
            offset += line.size();
        }
        seed_count += static_cast<Index>(batch.lines.size());
        return true;
    }

    Array<double> render(Array<double> noise, const std::string& kernel) const {
        check_texture(g, noise, kernel);
        align_input(noise);
        Array<double> result({g.ny, g.nx});
        const auto* texture = noise.data();
        auto* dst = result.mutable_data();
        {
            py::gil_scoped_release release;
            Detector image(g, texture, steps, kernel == "hann", dst);
            for (const auto& batch : batches)
                image.accumulate(static_cast<Index>(batch.lines.size()), batch.span, nullptr,
                                 nullptr, 0.0, false, &batch);
            image.normalize();
        }
        return result;
    }
};

// Interpret Python's permutation as ranks in the row-major finite support.
// Mark consumed ranks in the temporary lookup, never in a borrowed array.
std::vector<Index> seed_order(const Point* field, Index size, const Index* permutation, Index count) {
    std::vector<Index> pixels;
    pixels.reserve(count);
    for (Index i = 0; i < size; ++i) {
        if (!valid(field[i])) continue;
        if (static_cast<Index>(pixels.size()) == count)
            throw std::invalid_argument("Too few Fast LIC seed ranks.");
        pixels.push_back(i);
    }
    if (static_cast<Index>(pixels.size()) != count)
        throw std::invalid_argument("Too many Fast LIC seed ranks.");
    std::vector<Index> order(count);
    for (Index i = 0; i < count; ++i) {
        const Index rank = permutation[i];
        if (rank < 0 || rank >= count || pixels[rank] < 0)
            throw std::invalid_argument("Expected a permutation of the finite pixels.");
        order[i] = pixels[rank];
        pixels[rank] = -1;
    }
    return order;
}

py::tuple fast(Array<Point> field, Array<double> noise, Index steps, double step,
               const std::string& kernel, const py::array& permutation, Index max_bytes) {
    align_input(field);
    align_input(noise);
    const Grid g = grid(field);
    check_texture(g, noise, kernel);
    if (steps < 1 || steps > limit - 64 || !(step > 0 && step <= 1) || max_bytes < 0)
        throw py::value_error("Invalid Fast LIC settings or negative cache budget.");
    const char kind = permutation.dtype().kind();
    if (permutation.ndim() != 1 || permutation.size() > field.size() || (kind != 'i' && kind != 'u'))
        throw py::value_error("Expected a 1-D integer permutation of the finite pixels.");
    auto ranks = Array<Index>::ensure(permutation);
    if (!ranks) throw py::value_error("Cannot convert Fast LIC seed ranks.");
    align_input(ranks);
    const auto* order = ranks.data();
    const auto* vectors = field.data();
    const auto* texture = noise.data();
    const Index size = field.size(), count = ranks.size();
    const auto budget = static_cast<std::size_t>(max_bytes);
    std::unique_ptr<FastPlan> plan;
    if (budget >= sizeof(FastPlan)) plan = std::make_unique<FastPlan>(g, steps);
    Array<double> result({g.ny, g.nx});
    auto* dst = result.mutable_data();
    {
        py::gil_scoped_release release;
        auto seeds = seed_order(vectors, size, order, count);
        Detector image(g, texture, steps, kernel == "hann", dst);
        // Match _seed_batches, including the short final traces in each block.
        const Index reach = std::clamp<Index>(2 * steps, 8, 64);
        const Index batch = std::min(std::max<Index>(64, count / reach), limit / (steps + reach));
        const Index block = 128 * batch;
        for (Index start = 0; start < count; start += block) {
            Index first = start, end = std::min(count, start + block);
            const Index threshold = (end - first) / 100;
            while (first < end) {
                Index next = first;
                for (Index i = first; i < end; ++i)
                    if (image.support[seeds[i]] == 0) seeds[next++] = seeds[i];
                end = next;
                if (end == first) break;
                const Index span = end - first <= threshold ? 0 : reach;
                const Index n = std::min(batch, end - first);
                image.accumulate(n, span, vectors, seeds.data() + first, step, plan != nullptr);
                if (plan && !plan->retain(image.work, span, budget)) plan.reset();
                first += n;
            }
        }
        image.normalize();
    }
    return py::make_tuple(result, std::move(plan));
}

}  // namespace

void bind_fast(py::module_& m) {
    py::class_<FastPlan>(m, "FastLICPlan")
        .def_property_readonly("nbytes", &FastPlan::nbytes)
        .def_readonly("seed_count", &FastPlan::seed_count)
        .def("render", &FastPlan::render, "Reuse the recorded paths with a new noise image and kernel.",
             py::arg("noise"), py::arg("kernel"));
    m.def("lic_fast", &fast,
          "Compute a Fast LIC texture and optionally retain its paths under a byte budget.",
          py::arg("field"), py::arg("noise"), py::arg("steps"), py::arg("step"),
          py::arg("kernel"), py::arg("permutation"), py::arg("max_bytes"));
    m.def("lic_fast_batch", &fast_batch,
          "Return ordered pixel IDs, weighted LIC intensities and hit weights for one group of seeds.",
          py::arg("field"), py::arg("noise"), py::arg("indices"), py::arg("span"),
          py::arg("steps"), py::arg("step"), py::arg("kernel"));
}

}  // namespace lic
