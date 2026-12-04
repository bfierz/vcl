# VCL

VCL (Visual Computing Library) is a C++17 library for geometry, math, SIMD, compute and graphics backends.

## Language

### Language-standard support

**stdext shim**:
An alias in the `stdext` namespace (headers in `vcl/core/`) that stands in for a standard-library type VCL's minimum C++ standard lacks. Only `stdext::span` and `stdext::make_span` remain, backed by `absl::Span`, until VCL requires C++20.
_Avoid_: polyfill, compat type, `std` extension

**Compatibility macro**:
A `VCL_*` preprocessor macro whose only job is to hide differences between C++ standard versions (for example `VCL_IF_CONSTEXPR`, `VCL_HAS_STDCXX17`). Platform and ISA macros (`VCL_ARCH_*`, `VCL_VECTORIZE_*`, `VCL_STRONG_INLINE`, `VCL_CALLBACK`) are not compatibility macros.
_Avoid_: feature macro, portability macro

**Curated check set**:
The `modernize-*` clang-tidy checks listed in `.clang-tidy` that VCL enforces in CI. A check is in the set only if the whole tree passes it.
_Avoid_: tidy profile, lint rules
