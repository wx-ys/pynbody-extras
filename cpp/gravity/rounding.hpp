#pragma once
// Include first, only in the direct and Barnes-Hut translation units.
// A compiler may fuse different products when one more output is live
// or when a packed loop has a scalar remainder. Round the accumulations
// as written in every specialization. Explicit std::fma in the distance
// and periodic displacement kernels remains available.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif
