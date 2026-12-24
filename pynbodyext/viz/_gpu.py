"""WebGPU kernels for display buffers only. Import the optional driver on dispatch."""

import numpy as np

# One work item per point, depth pixel or colour component. The second grid
# dimension keeps large particle sets within WebGPU's per-axis dispatch limit.
_MAIN = """
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id: vec3<u32>,
        @builtin(num_workgroups) groups: vec3<u32>) {
    let i = id.x + id.y * groups.x * 128u;
    if (i < arrayLength(&output)) {
        output[i] = evaluate(i);
    }
}
"""

# Return a sentinel for clipped points. Back on the host both implementations
# use the same double precision accumulation without floating point atomics.
PARTICLES = """
@group(0) @binding(0) var<storage, read_write> output: array<u32>;
@group(0) @binding(1) var<storage, read> pos: array<f32>;
@group(0) @binding(2) var<storage, read> camera: array<vec4<f32>>;

fn evaluate(i: u32) -> u32 {
    let p = vec3<f32>(pos[3u*i], pos[3u*i+1u], pos[3u*i+2u]);
    let local = vec3<f32>(dot(p, camera[0].xyz), dot(p, camera[1].xyz), dot(p, camera[2].xyz));
    let size = vec3<f32>(camera[0].w, camera[1].w, camera[2].w);
    let res = vec2<u32>(camera[3].xy);
    // A float32 dot product can move a point across an edge. Reserve an
    // additional code for ambiguous locations to be resolved on the CPU.
    let scale = max(abs(p.x), max(abs(p.y), abs(p.z)));
    let bound = 1.0e-6 * (vec3<f32>(scale) + size);
    if (any(abs(local) > 0.5 * size + bound)) {
        return res.x * res.y;
    }
    let pixel = (local.xy / size.xy + vec2<f32>(0.5)) * camera[3].xy;
    if (abs(abs(local.z) - 0.5 * size.z) <= bound.z ||
        any(abs(pixel - round(pixel)) <= bound.xy / size.xy * camera[3].xy)) {
        return res.x * res.y + 1u;
    }
    let xy = vec2<u32>(pixel);
    return xy.x + xy.y * res.x;
}
"""

_SPH = """
@group(0) @binding(0) var<storage, read_write> output: array<Sample>;
@group(0) @binding(1) var<storage, read> sources: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> offsets: array<u32>;
@group(0) @binding(3) var<storage, read> indices: array<u32>;
@group(0) @binding(4) var<storage, read> kernel: array<f32>;
@group(0) @binding(5) var<storage, read> geometry: array<f32>;
@group(0) @binding(6) var<storage, read> anchors: array<vec2<f32>>;

fn evaluate(i: u32) -> Sample {
    let nx = u32(geometry[0]);
    let tileSize = u32(geometry[1]);
    let pixel = vec2<u32>(i % nx, i / nx);
    let tile = (pixel.y / tileSize) * ((nx + tileSize - 1u) / tileSize) + (pixel.x / tileSize);
    let step = vec2<f32>(geometry[2], geometry[3]);
    let n = arrayLength(&kernel);
    var value = Accumulator(0.0);
    for (var k = offsets[tile]; k < offsets[tile + 1u]; k++) {
        let source = indices[k];
        let p = sources[source];
        let delta = vec2<f32>(pixel) - anchors[source];
        let q = (delta * step + p.xy) / p.z;
        let q2 = dot(q, q);
        if (q2 < 4.0) {
            value += kernel[u32(0.25 * q2 * f32(n))] * signal(source);
        }
    }
    return pack(value);
}
"""

SPH = (
    """
alias Sample = f32;
alias Accumulator = f32;
fn signal(source: u32) -> f32 { return sources[source].w; }
fn pack(value: f32) -> f32 { return value; }
"""
    + _SPH
)

# Three scalar fields have the same 12-byte stride as a contiguous NumPy
# RGB triple. WGSL arrays of vec3<f32> would leave four padding bytes.
SPH_RGB = (
    """
struct Sample { red: f32, green: f32, blue: f32 }
alias Accumulator = vec3<f32>;
@group(0) @binding(7) var<storage, read> green_blue: array<vec2<f32>>;
fn signal(source: u32) -> vec3<f32> {
    return vec3<f32>(sources[source].w, green_blue[source]);
}
fn pack(value: vec3<f32>) -> Sample { return Sample(value.x, value.y, value.z); }
"""
    + _SPH
)

SURFACE = """
@group(0) @binding(0) var<storage, read_write> output: array<f32>;
@group(0) @binding(1) var<storage, read> depth: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read> y: array<f32>;
@group(0) @binding(4) var<storage, read> light: array<f32>;

fn neighbour(i: u32, other: u32) -> u32 {
    return select(i, other, depth[other].y > 0.0);
}

fn evaluate(i: u32) -> f32 {
    if (depth[i].y == 0.0) { return 0.0; }
    let nx = arrayLength(&x);
    let col = i % nx;
    let row = i / nx;
    let left = neighbour(i, i - min(1u, col));
    let right = neighbour(i, i + min(1u, nx - 1u - col));
    let bottom = neighbour(i, i - min(1u, row) * nx);
    let top = neighbour(i, i + min(1u, arrayLength(&y) - 1u - row) * nx);
    var dx = 0.0;
    var dy = 0.0;
    if (left != right) { dx = (depth[right].x - depth[left].x) / (x[right % nx] - x[left % nx]); }
    if (bottom != top) { dy = (depth[top].x - depth[bottom].x) / (y[top / nx] - y[bottom / nx]); }
    let normal = normalize(vec3<f32>(dx * light[4], dy * light[4], 1.0));
    let illumination = dot(normal, vec3<f32>(light[0], light[1], light[2]));
    return light[3] + (1.0 - light[3]) * clamp(illumination, 0.0, 1.0);
}
"""

HDR = """
@group(0) @binding(0) var<storage, read_write> output: array<f32>;
@group(0) @binding(1) var<storage, read> rgb: array<f32>;
@group(0) @binding(2) var<storage, read> white: array<f32>;

fn evaluate(i: u32) -> f32 {
    return max(0.0, rgb[i]) / white[0];
}
"""


def compute(shader: str, count: int, *buffers: np.ndarray) -> np.ndarray:
    """Run an isolated buffer computation on wgpu's default device."""
    try:
        import wgpu
        from wgpu.utils.compute import compute_with_buffers
    except (ImportError, OSError) as exc:
        raise RuntimeError("Install the gpu extra and a WebGPU driver to use this preview.") from exc

    with np.errstate(over="ignore"):
        inputs = {
            i: np.ascontiguousarray(array, dtype=np.uint32 if array.dtype == np.uint32 else np.float32)
            for i, array in enumerate(buffers, 1)
        }
    if any(not np.isfinite(values).all() for values in inputs.values()):
        raise RuntimeError("Preview data exceed the WebGPU float32 range.")
    if shader == SURFACE and any((np.diff(inputs[i]) <= 0).any() for i in (2, 3)):
        raise RuntimeError("Pixel spacing is too small for WebGPU float32 coordinates.")
    if shader == SPH and (inputs[1][:, 2:] < np.finfo(np.float32).tiny).any():
        raise RuntimeError("SPH smoothing length or mass scale is too small for WebGPU float32.")
    if shader == HDR and inputs[2][0] < np.finfo(np.float32).tiny:
        raise RuntimeError("White point is too small for WebGPU float32 radiance.")
    groups = (count + 127) // 128
    width = min(groups, 65535)
    dispatch = (width, (groups + width - 1) // width, 1)
    fmt = "I" if shader == PARTICLES else "f"
    output = (count, 3, fmt) if shader == SPH_RGB else (count, fmt)
    try:
        result = compute_with_buffers(inputs, {0: output}, shader + _MAIN, n=dispatch)
    except (wgpu.GPUError, wgpu.GPUPipelineError, OSError) as exc:
        raise RuntimeError(f"WebGPU preview failed: {exc}") from exc
    values = np.asarray(result[0])
    if fmt == "f" and not np.isfinite(values).all():
        raise RuntimeError("Preview output exceeds the WebGPU float32 range.")
    return values
