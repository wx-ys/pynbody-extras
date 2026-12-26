// Fast LIC on prepared detector fields. Each worker owns an entire streamline.
#include "lic.hpp"

#include <algorithm>
#include <memory>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#include <string>
#include <vector>

#if (defined(__SSE2__) || defined(_M_X64)) && !defined(PYNBODYEXT_LIC_SCALAR)
#include <emmintrin.h>
#define LIC_SSE2 1
#endif

// The scalar interpolator and SIMD lanes must round the two products
// separately at both levels of the bilinear interpolation.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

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

// Preserve both interpolation stages with two double-precision fractions.
// Bits 0-28 address the cell. Bit 29 marks an exact axis coordinate.
// Bits 30-31 record the nearest hit chosen during the original walk,
// including ties at half pixels. Larger grids still render without a plan.
using Cell = std::uint32_t;
constexpr Cell cell_limit = Cell{1} << 29;
constexpr Cell single_axis = cell_limit;
constexpr Cell cell_mask = cell_limit - 1;
constexpr std::size_t sample_bytes = sizeof(std::uint8_t) + 2 * sizeof(double);
#ifdef LIC_SSE2
constexpr int simd_width = 2;
#else
constexpr int simd_width = 1;
#endif

// Adjacent seeds share a compact slab of hit rows. Two bit planes encode
// four disjoint ranges of output pixels, with one bit per lane in each plane.
using Bits = std::uint64_t;
constexpr Index lanes = 64;
constexpr int bands = 4;

struct Routes {
    Bits low, high;

    Bits select(int band) const {
        return ((band & 1) ? low : ~low) & ((band & 2) ? high : ~high);
    }
};

#ifdef _OPENMP
int first_lane(Bits mask) {
#if defined(_M_X64)
    unsigned long i;
    _BitScanForward64(&i, mask);
    return static_cast<int>(i);
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(mask);
#else
    int i = 0;
    while (!(mask & 1)) {
        ++i;
        mask >>= 1;
    }
    return i;
#endif
}
#endif

// The batch limit bounds all three indices, including a truncated path's
// offset. The first cell is absolute. Subsequent cells use local steps.
struct StoredLine {
    Cell left, right, offset, base;
};

struct Geometry {
    Index span;
    std::vector<StoredLine> lines;
    std::unique_ptr<std::uint8_t[]> codes;
    std::unique_ptr<double[]> fx, fy;
    std::unique_ptr<Routes[]> routes;
    Cell jumps[25];

    // One byte carries a 5 x 5 displacement and the three stencil flags.
    // A normalized RK2 step spans at most one pixel per axis in exact
    // arithmetic. Include the next cell for rounding near an integer.
    bool store(Index i, const Point* path, Index width, Index steps, Cell chunk,
               Routes* masks, Index blocks) {
        auto& line = lines[i];
        Index x = static_cast<Index>(path->real()), y = static_cast<Index>(path->imag());
        line.base = static_cast<Cell>(y * width + x);
        const Bits lane = Bits{1} << (i % lanes);
        const Index length = line.right - line.left + 1;
        for (Index j = 0; j < length; ++j) {
            const Point p = path[j];
            const Index col = static_cast<Index>(p.real()), row = static_cast<Index>(p.imag());
            const Index dx = col - x, dy = row - y;
            if (dx < -2 || dx > 2 || dy < -2 || dy > 2) return false;
            const Index k = line.offset + j;
            const int right = std::nearbyint(p.real()) > col;
            const int down = std::nearbyint(p.imag()) > row;
            fx[k] = p.real() - col;
            fy[k] = p.imag() - row;
            const int axis = !fx[k] || !fy[k];
            codes[k] = static_cast<std::uint8_t>(12 + dy * 5 + dx
                                               + (axis << 5) + (right << 6) + (down << 7));
            const Index hit = line.left + j - steps;
            if (masks && hit >= 0 && hit <= 2 * span) {
                const auto pixel = static_cast<Cell>((row + down) * width + col + right);
                const int band = (pixel >= chunk) + (pixel >= 2 * chunk) + (pixel >= 3 * chunk);
                Routes& route = masks[hit * blocks];
                if (band & 1) route.low |= lane;
                if (band & 2) route.high |= lane;
            }
            x = col;
            y = row;
        }
        return true;
    }
};

// At an exact grid point reuse its address rather than reading a zero-weight
// neighbour. Such a neighbour can be outside the image or contain NaN.
inline double bilinear(const double* data, Index nx, double x, double y) {
    const Index right = x != 0, down = y != 0 ? nx : 0;
    const double a = data[0] * (1 - x) + data[right] * x;
    const double b = data[down] * (1 - x) + data[down + right] * x;
    return a * (1 - y) + b * y;
}

// Tracing only emits in-bounds points with a valid tangent.
inline double bilinear(const double* data, Index nx, Point p) {
    const Index x = static_cast<Index>(p.real()), y = static_cast<Index>(p.imag());
    return bilinear(data + y * nx + x, nx, p.real() - x, p.imag() - y);
}

void resample(const Geometry& saved, Segment line, const double* noise,
              Index nx, bool simd, double* samples, Cell base, Cell* cell) {
    const auto* codes = saved.codes.get() + line.offset;
    for (Index i = 0; i < line.size(); ++i) {
        // Adding an unsigned displacement wraps back to the traced cell.
        base += saved.jumps[codes[i] & 31];
        cell[i] = base | ((static_cast<Cell>(codes[i]) >> 5) << 29);
    }
    const auto* x = saved.fx.get() + line.offset;
    const auto* y = saved.fy.get() + line.offset;
    Index j = 0;
#ifdef LIC_SSE2
    if (simd) {
        const auto one = _mm_set1_pd(1);
        for (; j + 1 < line.size(); j += 2) {
            const auto* a = noise + (cell[j] & cell_mask);
            const auto* b = noise + (cell[j + 1] & cell_mask);
            if ((cell[j] | cell[j + 1]) & single_axis) {
                samples[j] = bilinear(a, nx, x[j], y[j]);
                samples[j + 1] = bilinear(b, nx, x[j + 1], y[j + 1]);
                continue;
            }
            const auto dx = _mm_loadu_pd(x + j), dy = _mm_loadu_pd(y + j);
            const auto left = _mm_sub_pd(one, dx);
            const auto a0 = _mm_loadu_pd(a), a1 = _mm_loadu_pd(a + nx);
            const auto b0 = _mm_loadu_pd(b), b1 = _mm_loadu_pd(b + nx);
            const auto lo = _mm_add_pd(_mm_mul_pd(_mm_unpacklo_pd(a0, b0), left),
                                       _mm_mul_pd(_mm_unpackhi_pd(a0, b0), dx));
            const auto hi = _mm_add_pd(_mm_mul_pd(_mm_unpacklo_pd(a1, b1), left),
                                       _mm_mul_pd(_mm_unpackhi_pd(a1, b1), dx));
            _mm_storeu_pd(samples + j, _mm_add_pd(_mm_mul_pd(lo, _mm_sub_pd(one, dy)),
                                                   _mm_mul_pd(hi, dy)));
        }
    }
#endif
    for (; j < line.size(); ++j)
        samples[j] = bilinear(noise + (cell[j] & cell_mask), nx, x[j], y[j]);
}

// Both components use the same neighbours. Process them in the two
// double lanes of one register, preserving the two interpolation stages.
#ifdef LIC_SSE2
Point field_at(const Grid& g, const Point* field, Point p) {
    const double x = p.real(), y = p.imag();
    if (!(x >= 0 && x <= g.nx - 1 && y >= 0 && y <= g.ny - 1)) return {NAN, 0};
    const Index i = static_cast<Index>(x), j = static_cast<Index>(y);
    const double fx = x - i, fy = y - j;
    const auto* top = reinterpret_cast<const double*>(field + j * g.nx + i);
    const auto* bottom = fy == 0 ? top : top + 2 * g.nx;
    const int stride = fx == 0 ? 0 : 2;
    const auto a = _mm_set1_pd(1 - fx), b = _mm_set1_pd(fx);
    const auto lo = _mm_add_pd(_mm_mul_pd(_mm_loadu_pd(top), a), _mm_mul_pd(_mm_loadu_pd(top + stride), b));
    const auto hi = _mm_add_pd(_mm_mul_pd(_mm_loadu_pd(bottom), a), _mm_mul_pd(_mm_loadu_pd(bottom + stride), b));
    Point v;
    _mm_storeu_pd(reinterpret_cast<double*>(&v), _mm_add_pd(_mm_mul_pd(lo, _mm_set1_pd(1 - fy)),
                                                           _mm_mul_pd(hi, _mm_set1_pd(fy))));
    return v;
}
#endif

Segment trace(const Grid& g, const Point* field, Index seed, Index radius, double step, Point* path) {
    const Point centre(static_cast<double>(seed % g.nx), static_cast<double>(seed / g.nx));
    const Point initial = direction(field[seed]);
    if (initial.real() < 0 || (initial.real() == 0 && initial.imag() < 0)) step = -step;
    path[radius] = centre;
    Index left = radius, right = radius;
    for (int arm : {-1, 1}) {
        Point p = centre, tangent = initial;
        for (Index k = 1; k <= radius; ++k) {
#ifdef LIC_SSE2
            const double delta = arm * step;
            const Point mid = p + (0.5 * delta) * tangent;
            p += delta * direction(field_at(g, field, mid));
            tangent = direction(field_at(g, field, p));
            if (!valid(tangent)) break;
#else
            p = g.advance(field, p, tangent, arm * step);
#endif
            if (!valid(p)) break;
            const Index i = radius + arm * k;
            path[i] = p;
            if (arm < 0) left = i;
            else right = i;
        }
    }
    return {left, right, left};
}

template<class Id>
struct Hits {
    Id* ids;
    double* values;
    double* weights;
};

template<class Id>
void convolve(const Grid& g, const double* noise, Index span, Index steps,
              const Point* basis, const Point* path, Segment line, Prefix* prefix,
              Index stride, Index column, Hits<Id> out, const Geometry* saved,
              double* samples, bool simd, Cell base, Cell* cells) {
    const Index left = line.left, right = line.right;
    const auto* points = saved ? nullptr : path + line.offset;
    if (saved) resample(*saved, line, noise, g.nx, simd, samples, base, cells);
    Prefix sum{};
    for (Index i = left; i <= right; ++i) {
        const double value = saved ? samples[i - left] : bilinear(noise, g.nx, points[i - left]);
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
    // Emit one seed column. All lanes, including truncated ends, are written.
    for (Index i = steps; i <= steps + 2 * span; ++i) {
        const Index row = (i - steps) * stride + column;
        if (i < left || i > right) {
            out.ids[row] = 0;
            out.values[row] = 0;
            if (!saved) out.weights[row] = 0;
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
        double weight;
        if (saved) {
            const Index j = line.offset + (i - left);
            const Cell cell = cells[i - left];
            // Use the recorded nearbyint decisions for both the destination
            // and its distance, even when rounding is directed.
            const int dx = (cell >> 30) & 1, dy = cell >> 31;
            out.ids[row] = static_cast<Id>((cell & cell_mask) + dx + dy * g.nx);
            weight = (1 - std::abs(saved->fx[j] - dx)) * (1 - std::abs(saved->fy[j] - dy));
        } else {
            const Point p = points[i - left];
            const double x = std::nearbyint(p.real()), y = std::nearbyint(p.imag());
            out.ids[row] = static_cast<Id>(static_cast<Index>(y) * g.nx + static_cast<Index>(x));
            weight = (1 - std::abs(p.real() - x)) * (1 - std::abs(p.imag() - y));
            out.weights[row] = weight;
        }
        out.values[row] = stats.imag() > 0 ? (stats.real() / stats.imag()) * weight : 0;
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
    std::vector<double> samples;
    std::vector<Cell> cells;

    bool simd = true;

    Workspace(Grid grid, const double* data, Index n, bool taper)
        : g(grid), noise(data), steps(n), hann(taper) {}

    template<class Id>
    void run(const Point* field, const Index* seeds, Index count, Index span, double step,
             Hits<Id> out, bool tiled = false, bool record = false, const Geometry* saved = nullptr) {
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
        if (saved) {
            samples.resize(length * workers);
            cells.resize(length * workers);
        } else {
            positions.resize(length * (record ? count : workers));
        }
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
            Cell origin = 0;
            const Point* path;
            if (saved) {
                const auto& stored = saved->lines[i];
                line = {static_cast<Index>(stored.left), static_cast<Index>(stored.right),
                        static_cast<Index>(stored.offset)};
                origin = stored.base;
                path = nullptr;
            } else {
                const Index offset = (record ? i : thread) * length;
                line = trace(g, field, seeds[i], span + steps, step, positions.data() + offset);
                line.offset += offset;
                path = positions.data();
                if (record) lines[i] = line;
            }
            const Index base = tiled ? (i / lanes) * lanes : 0;
            const Index stride = tiled ? std::min(lanes, count - base) : count;
            convolve(g, noise, span, steps, taper, path, line, prefix.data() + thread * length,
                     stride, base * (2 * span + 1) + (i - base), out,
                     saved, saved ? samples.data() + thread * length : nullptr,
                     simd, origin, saved ? cells.data() + thread * length : nullptr);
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
        work.run(vectors, seeds, count, span, step, Hits<Index>{hits, values, weights});
    }
    return py::make_tuple(hit_ids, contributions, hit_weights);
}

struct Detector {
    Workspace work;
    double* output;
    std::vector<double> support;
    std::unique_ptr<double[]> values, weights;
    std::unique_ptr<Cell[]> compact;
    std::unique_ptr<Index[]> wide;
    Index capacity = 0;

    Detector(Grid g, const double* noise, Index steps, bool hann, double* dst, bool replay = false)
        : work(g, noise, steps, hann), output(dst), support(replay ? 0 : g.nx * g.ny) {
        std::fill_n(output, g.nx * g.ny, 0.0);
    }

    void accumulate(Index count, Index span, const Point* field, const Index* seeds,
                    double step, bool record, const Geometry* saved = nullptr) {
        const Index size = count * (2 * span + 1);
        const bool tiled = work.g.nx * work.g.ny <= cell_limit;
        // Every slot is overwritten, so reuse uninitialized arrays across
        // batches. Replay needs only 12 scratch bytes per emitted slot.
        if (size > capacity) {
            capacity = size;
            values.reset(new double[size]);
            if (!saved) weights.reset(new double[size]);
            if (tiled) compact.reset(new Cell[size]);
            else wide.reset(new Index[size]);
        }
        if (!tiled) {
            work.run(field, seeds, count, span, step, Hits<Index>{wide.get(), values.get(), weights.get()});
            for (Index i = 0; i < size; ++i) {
                output[wide[i]] += values[i];
                support[wide[i]] += weights[i];
            }
            return;
        }
        work.run(field, seeds, count, span, step, Hits<Cell>{compact.get(), values.get(), weights.get()},
                 true, record, saved);
        const Index rows = 2 * span + 1;
#ifdef _OPENMP
        if (saved && saved->routes && omp_get_max_threads() > 1) {
            // Each output pixel has one owner. Iterating set bits from low
            // to high preserves the serial sample-major, seed-minor order.
            const int workers = std::min(bands, omp_get_max_threads());
            #pragma omp parallel for num_threads(workers) schedule(static)
            for (int band = 0; band < bands; ++band) {
                const Routes* masks = saved->routes.get();
                for (Index row = 0; row < rows; ++row) {
                    for (Index i = 0; i < count; i += lanes) {
                        const Index width = std::min(lanes, count - i);
                        const Index first = i * rows + row * width;
                        const Bits valid = ~Bits{0} >> (lanes - width);
                        Bits active = (masks++)->select(band) & valid;
                        for (; active; active &= active - 1) {
                            const Index j = first + first_lane(active);
                            output[compact[j]] += values[j];
                        }
                    }
                }
            }
            return;
        }
#endif
        for (Index row = 0; row < rows; ++row) {
            for (Index i = 0; i < count; i += lanes) {
                const Index width = std::min(lanes, count - i);
                const Index first = i * rows + row * width;
                for (Index j = first; j < first + width; ++j) {
                    output[compact[j]] += values[j];
                    if (!saved) support[compact[j]] += weights[j];
                }
            }
        }
    }

    void normalize(const std::vector<double>& mass) {
        for (std::size_t i = 0; i < mass.size(); ++i)
            output[i] = mass[i] > 0 ? output[i] / mass[i] : NAN;
    }
};

struct FastPlan {
    Grid g;
    Index steps, seed_count = 0, sample_count = 0;
    std::vector<double> support;
    std::vector<Geometry> batches;
    std::size_t payload;

    FastPlan(Grid grid, Index n, std::size_t normalization_bytes)
        : g(grid), steps(n), payload(normalization_bytes) {}

    std::size_t nbytes() const {
        return sizeof(FastPlan) + batches.capacity() * sizeof(Geometry) + payload;
    }

    bool retain(const Workspace& work, Index span, std::size_t budget) {
        std::size_t count = 0;
        for (const auto& line : work.lines) count += line.size();
        const Index lines = static_cast<Index>(work.lines.size());
        const Index rows = 2 * span + 1;
        const Index blocks = (lines + lanes - 1) / lanes;
        // Avoid mask setup on small or heavily truncated batches.
        Index masks = 0;
#ifdef _OPENMP
        const auto slots = static_cast<std::size_t>(rows * lines);
        if (slots >= 32768 && slots <= count) masks = rows * blocks;
#endif
        const auto needed = count * sample_bytes + work.lines.size() * sizeof(StoredLine)
                          + masks * sizeof(Routes);
        if (needed > budget - nbytes()) return false;
        batches.emplace_back();
        if (nbytes() > budget - needed) return false;
        auto& batch = batches.back();
        batch.span = span;
        batch.lines.resize(work.lines.size());
        for (Index i = 0; i < 25; ++i)
            batch.jumps[i] = static_cast<Cell>((i / 5 - 2) * g.nx + (i % 5 - 2));
        payload += needed + (batch.lines.capacity() - batch.lines.size()) * sizeof(StoredLine);
        if (nbytes() > budget) return false;
        batch.codes.reset(new std::uint8_t[count]);
        batch.fx.reset(new double[count]);
        batch.fy.reset(new double[count]);
        Index offset = 0;
        for (std::size_t i = 0; i < batch.lines.size(); ++i) {
            const auto& line = work.lines[i];
            batch.lines[i] = {static_cast<Cell>(line.left), static_cast<Cell>(line.right),
                              static_cast<Cell>(offset), 0};
            offset += line.size();
        }
        if (masks) batch.routes.reset(new Routes[masks]{});
        const auto chunk = static_cast<Cell>((g.nx * g.ny + bands - 1) / bands);
        int failed = 0;
        // One worker owns each 64-seed block and all its route bits. The
        // untouched bits of a truncated slot select pixel zero's band.
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(count >= 8192) reduction(|:failed)
#endif
        for (Index block = 0; block < blocks; ++block) {
            Routes* route = masks ? batch.routes.get() + block : nullptr;
            const Index end = std::min(lines, (block + 1) * lanes);
            for (Index i = block * lanes; i < end; ++i) {
                const Point* path = work.positions.data() + work.lines[i].offset;
                if (!batch.store(i, path, g.nx, steps, chunk, route, blocks)) failed = 1;
            }
        }
        if (failed) return false;
        sample_count += offset;
        seed_count += static_cast<Index>(batch.lines.size());
        return true;
    }

    Array<double> render(Array<double> noise, const std::string& kernel, bool simd) const {
        check_texture(g, noise, kernel);
        align_input(noise);
        Array<double> result({g.ny, g.nx});
        const auto* texture = noise.data();
        auto* dst = result.mutable_data();
        {
            py::gil_scoped_release release;
            Detector image(g, texture, steps, kernel == "hann", dst, true);
            image.work.simd = simd;
            for (const auto& batch : batches)
                image.accumulate(static_cast<Index>(batch.lines.size()), batch.span, nullptr,
                                 nullptr, 0.0, false, &batch);
            image.normalize(support);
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
    Array<double> result({g.ny, g.nx});
    auto* dst = result.mutable_data();
    {
        py::gil_scoped_release release;
        auto seeds = seed_order(vectors, size, order, count);
        Detector image(g, texture, steps, kernel == "hann", dst);
        // Hit support is independent of noise and kernel. Transfer its
        // allocation to the plan after the first render, counting capacity.
        const auto support_bytes = image.support.capacity() * sizeof(double);
        if (size <= cell_limit && budget >= sizeof(FastPlan) + support_bytes)
            plan = std::make_unique<FastPlan>(g, steps, support_bytes);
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
        image.normalize(image.support);
        if (plan) plan->support = std::move(image.support);
    }
    return py::make_tuple(result, std::move(plan));
}

}  // namespace

void bind_fast(py::module_& m) {
    py::class_<FastPlan>(m, "FastLICPlan")
        .def_property_readonly("nbytes", &FastPlan::nbytes)
        .def_readonly("seed_count", &FastPlan::seed_count)
        .def_readonly("sample_count", &FastPlan::sample_count)
        .def_property_readonly("simd_width", [](const FastPlan&) { return simd_width; })
        .def("render", &FastPlan::render, "Reuse the recorded paths with a new noise image and kernel.",
             py::arg("noise"), py::arg("kernel"), py::arg("simd") = true);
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
