# 3. Poisson solvers find active cells from the stencil centre; the diagonal shift applies only to active cells

Date: 2026-11-24

## Status

Accepted

## Context

The Poisson solvers (`vcl.math`'s `poisson{1,2,3}dsolver_{cg,jacobi}.h` and `vcl.math.cuda`'s 3D CG and Jacobi) take a skip mask only when the stencil is built. After that, every solver treats a cell as active when its centre coefficient `Ac` is nonzero. `makePoissonStencil` added the diagonal shift `o` to every cell, masked cells included. With `o ≠ 0`, masked cells got `Ac = o` and were solved as if they were active.

## Decision

- A cell is active exactly when `Ac != 0`. The solvers keep using the stencil centre as the activity flag and never receive the skip mask.
- `makePoissonStencil` (CPU and CUDA) gives masked cells `Ac = 0` and all their neighbour coefficients `0`. It adds `o` only to active cells.
- `o` is a Helmholtz-type diagonal shift for `(k·Δ + o)·u = f`. The header comment of `makePoissonStencil` says so.

## Alternatives considered

- **Pass the skip mask to the solvers explicitly:** this would separate "is active" from the coefficient values, but every solver context's API and every CUDA kernel signature would change. The stencil already encodes the mask once `o` stops leaking into masked cells.

## Consequences

- An active cell must never end up with `Ac == 0`. With `k = -1` the Laplacian part of `Ac` is positive, so this only fails when `o` exactly cancels it. Callers must not choose such an `o`.
- Code that relied on masked cells being solved with `Ac = o` changes behaviour. No caller in this repository does.
