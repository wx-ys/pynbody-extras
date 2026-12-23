// Included by scatter.cpp in namespace image. Share its strided input views
// and support clipping so the same candidates reach the same cell centres.

static py::array_t<double> scatter_sums(
    const py::array& position, const py::array& smoothing, const py::array& support,
    const std::vector<py::array>& values, const std::vector<py::array>& extras, const py::array& table,
    int h_power, double measure, const std::vector<double>& origins, const std::vector<double>& widths,
    const std::vector<long>& counts, const std::vector<std::int64_t>& strides,
    long low_row, long high_row, int threads, bool check_overflow) {
    if (position.ndim() != 2 || position.shape(1) != 2)
        throw py::value_error("scatter_sums expects position with shape (rows, 2)");
    const auto rows = position.shape(0);
    const auto fields = values.size();
    if (!fields || extras.size() != fields)
        throw py::value_error("Supply one extra weight column per field and at least one field");
    auto check_column = [rows](const py::array& a) {
        if (a.ndim() != 1 || a.shape(0) != rows)
            throw py::value_error("Expected one entry per row");
    };
    check_column(smoothing);
    check_column(support);
    for (const auto& a : values) check_column(a);
    for (const auto& a : extras) check_column(a);
    if (table.ndim() != 1 || h_power < 1)
        throw py::value_error("table must be one-dimensional and h_power positive");
    if (origins.size() != 2 || widths.size() != 2 || counts.size() != 2 || strides.size() != 2)
        throw py::value_error("Expected two-dimensional SPH grid geometry");
    for (int axis = 0; axis < 2; ++axis) {
        if (!std::isfinite(origins[axis]) || !std::isfinite(widths[axis]) || widths[axis] <= 0 || counts[axis] < 0)
            throw py::value_error("Invalid SPH grid geometry");
    }
    if (low_row < 0 || high_row < low_row || high_row > counts[0])
        throw py::value_error("Invalid SPH row slab");
    if (strides[0] != counts[1] || strides[1] != 1)
        throw py::value_error("Expected contiguous row-major SPH cell strides");

    const auto height = static_cast<std::size_t>(high_row - low_row);
    const auto width = static_cast<std::size_t>(counts[1]);
    if (height && width > max_pairs / fields / height)
        throw std::overflow_error("Too many SPH totals for a NumPy array");
    const auto cells = height * width;
    py::array_t<double> sums({static_cast<py::ssize_t>(fields), static_cast<py::ssize_t>(cells)});
    if (!cells) return sums;
    double* out = sums.mutable_data();
    std::fill_n(out, fields * cells, 0.0);
    if (!rows) return sums;

    const Samples pos(position), reach(support), smooth(smoothing), kernel(table);
    const auto table_size = static_cast<double>(table.shape(0));
    std::vector<Samples> samples, factors;
    samples.reserve(fields);
    factors.reserve(fields);
    for (const auto& a : values) samples.emplace_back(a);
    for (const auto& a : extras) factors.emplace_back(a);

    // Split the longer axis, including columns for single-row slabs. Each
    // worker scans the selected rows once, in order, and owns its cells.
    const int axis = height >= width ? 0 : 1;
    const auto span = std::max(height, width);
    int workers = 1;
#ifdef _OPENMP
    const int limit = threads > 0 ? std::min(threads, omp_get_num_procs()) : omp_get_max_threads();
    workers = static_cast<int>(std::min<std::size_t>(limit, span));
#endif
    // Keep adjacent workers' frequently written fields on separate cache lines.
    const auto stride = fields + 64 / sizeof(double);
    std::vector<double> sample(stride * workers), factor(stride * workers);
    int invalid = 0;
    {
        py::gil_scoped_release release;
        #pragma omp parallel for if(workers > 1) num_threads(workers) schedule(static) reduction(|:invalid)
        for (int part = 0; part < workers; ++part) {
            const auto boundary = [&](std::size_t i) {
                const auto offset = (span / workers) * i + std::min(i, span % workers);
                return (axis == 0 ? low_row : 0L) + static_cast<long>(offset);
            };
            const long begin = boundary(part), end = boundary(part + 1);
            double* x = sample.data() + stride * part;
            double* w = factor.data() + stride * part;
            for (py::ssize_t row = 0; row < rows; ++row) {
                const double px = pos(row, 0), py_coord = pos(row, 1);
                // A finite h may overflow to infinite support. Finite centres
                // and the output size check keep ranges_of safe in OpenMP.
                if (!std::isfinite(px) || !std::isfinite(py_coord) || std::isnan(reach(row))) {
                    invalid |= 1;
                    break;
                }
                Ranges r = ranges_of(pos, reach, row, 2, origins, widths, counts, low_row, high_row);
                if (!r.size || r.low[axis] >= end || r.high[axis] <= begin) continue;
                r.low[axis] = std::max(r.low[axis], begin);
                r.high[axis] = std::min(r.high[axis], end);
                for (std::size_t k = 0; k < fields; ++k) {
                    x[k] = samples[k](row);
                    w[k] = factors[k](row);
                }
                const double h = smooth(row);
                const double normalization = std::pow(h, static_cast<double>(h_power));
                for (long i = r.low[0]; i < r.high[0]; ++i) {
                    const auto base = static_cast<std::size_t>(i - low_row) * width;
                    const double cx = origins[0] + (static_cast<double>(i) + 0.5) * widths[0];
                    const double dx = cx - px;
                    for (long j = r.low[1]; j < r.high[1]; ++j) {
                        const double cy = origins[1] + (static_cast<double>(j) + 0.5) * widths[1];
                        const double dy = cy - py_coord;
                        double squared = dx * dx;
                        squared += dy * dy;
                        const double index = squared / (4.0 * h * h) * table_size;
                        if (!(index >= 0.0 && index < table_size)) continue;
                        const double common = kernel(static_cast<py::ssize_t>(index)) / normalization * measure;
                        if (common == 0.0 || !std::isfinite(common)) continue;
                        for (std::size_t k = 0; k < fields; ++k) {
                            const double weight = common * w[k];
                            if (!std::isfinite(weight)) {
                                if (fields > 1 && std::isfinite(w[k])) invalid |= 2;
                                continue;
                            }
                            if (!std::isfinite(x[k]) || weight == 0.0) continue;
                            // NumPy materializes x * weight before bincount.
                            // Force that rounding even with FMA contraction.
                            const volatile double product = x[k] * weight;
                            if (!std::isfinite(product)) invalid |= 2;
                            out[k * cells + base + j] += product;
                        }
                    }
                }
            }
        }
    }
    if (invalid & 1) throw py::value_error("Undefined SPH cell boundary");
    if (check_overflow && (invalid & 2))
        throw std::overflow_error("Replay overflowing SPH products with NumPy");
    return sums;
}

inline void register_scatter_sums(pybind11::module_& m) {
    m.def("scatter_sums", &scatter_sums, py::arg("position"), py::arg("smoothing"), py::arg("support"),
          py::arg("values"), py::arg("extras"), py::arg("table"), py::arg("h_power"), py::arg("measure"),
          py::arg("origins"), py::arg("widths"), py::arg("counts"), py::arg("strides"), py::arg("low_row"),
          py::arg("high_row"), py::arg("threads") = 0, py::arg("check_overflow") = false,
          "Ordered per-field SPH totals in a contiguous two-dimensional slab.");
}
