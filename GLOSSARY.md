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

### Poisson solvers

**Poisson problem**:
The discrete equation `(k·Δ + o)·u = f` on a regular 1D, 2D or 3D grid of cells with spacing `h`, solved for the unknowns `u`.
_Avoid_: Laplace problem (that is the special case `f = 0`, `o = 0`)

**Stencil**:
The per-cell coefficients of the discrete operator: one centre coefficient `Ac` and one left and one right neighbour coefficient per axis (`Ax_l`, `Ax_r`, `Ay_l`, …).
_Avoid_: Laplacian (for the stored coefficients), matrix

**Stencil scale** (`k`):
The factor that multiplies the discrete Laplacian. The usual Poisson problem uses `k = -1`.
_Avoid_: a (the parameter's name inside `makePoissonStencil`)

**Diagonal shift** (`o`):
A constant added to the centre coefficient of every active cell, giving a Helmholtz-type problem. It never applies to masked cells.
_Avoid_: offset, regularisation

**Skip mask**:
The per-cell flag the caller provides to mark which cells are excluded from the solve.
_Avoid_: blocker mask, obstacle mask

**Masked cell**:
A cell excluded by the skip mask. Its value is a fixed Dirichlet value that the solver reads but never changes. Obstacles and boundary layers are both modelled as masked cells.
_Avoid_: blocker, inactive cell, boundary cell

**Active cell**:
A cell the solver updates. Exactly the cells whose centre coefficient `Ac` is nonzero.
_Avoid_: interior cell (an active cell can sit on the grid edge)

**Grid edge**:
The outermost layer of cells in the grid. An active cell on the grid edge has no neighbour on one side and treats it as zero.
_Avoid_: boundary (ambiguous with Dirichlet boundary)

**Residual**:
The L2 norm ‖f − A·u‖₂ over the active cells. Every solver context reports this same quantity, and the precision `eps` is compared against it.
_Avoid_: error, squared residual
