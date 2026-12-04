# 2. Idiomatic C++17, kept that way by a curated clang-tidy gate

Date: 2026-11-24

## Status

Accepted

## Context

ADR-0001 made C++17 the minimum standard, but the code still carries C++11/14 workarounds: **stdext shims** for `optional`, `any` and `string_view` backed by abseil, abseil helpers for `index_sequence` and `conjunction`, **compatibility macros** (`VCL_HAS_STDCXX*`, `VCL_IF_CONSTEXPR`, `VCL_NOEXCEPT_PARAM`, `VCL_STL_CHRONO`), `<experimental/filesystem>` and Boost fallbacks in the tools, and pre-C++11 syntax (`NULL`, `typedef`, `register`). `.clang-tidy` enables broad check groups but nothing runs it.

## Decision

- The target stays C++17. Moving to C++20 needs its own ADR.
- The C++17 standard-library types replace the abseil ones. The `optional`, `any` and `string_view` shims are deleted and callers use `std::`. `stdext::span`/`make_span` stays as the only stdext shim, because C++17 has no `std::span`.
- Abseil stays for `absl::Span` and `absl::InlinedVector`. Abseil helpers that the standard library covers are replaced by their `std::` equivalents.
- `nonstd::expected` (in-tree expected-lite) stays: `std::expected` needs C++23.
- The tools use `<filesystem>` with no fallback, which removes VCL's last use of Boost.
- Compatibility macros are deleted outright, with no deprecated aliases. Public headers change without a deprecation window.
- Syntax modernization has two parts. One is mechanical fixes from a **curated check set** of `modernize-*` clang-tidy checks, one check per commit. The other is targeted hand edits that clang-tidy can't make: SFINAE to `if constexpr`, recursive variadics to fold expressions, `std::bind` to lambdas, inline variables, `std::size`/`std::data`, and deliberate `[[nodiscard]]`. `readability-*`, `performance-*` and `coreguidelines-*` are out of scope.
- Code a Linux build can't reach (D3D12, `.cu`, non-default ISA branches, Emscripten-only WebGPU paths) is covered by extra configurations where possible and by a manual pass otherwise.
- `.clang-tidy` is reduced to the curated check set. CI enforces it with `WarningsAsErrors`, and `VCL_ENABLE_CLANG_TIDY` runs the same checks locally.
- The curated check set (clang-tidy 18) is `modernize-` + `avoid-bind`, `concat-nested-namespaces`, `deprecated-headers`, `deprecated-ios-base-aliases`, `loop-convert`, `make-shared`, `make-unique`, `redundant-void-arg`, `replace-auto-ptr`, `replace-random-shuffle`, `shrink-to-fit`, `type-traits`, `unary-static-assert`, `use-auto` (default options), `use-bool-literals`, `use-emplace`, `use-equals-default`, `use-equals-delete`, `use-noexcept`, `use-nullptr`, `use-override`, `use-transparent-functors`, `use-uncaught-exceptions` and `use-using`. These are deliberately left out: `use-trailing-return-type`, `avoid-c-arrays`, `return-braced-init-list`, `use-nodiscard`, `pass-by-value` (it changes public signatures), `use-default-member-init`, `macro-to-enum` (it touches platform macros) and `raw-string-literal` (it adds noise to embedded shaders).
- `[[nodiscard]]` goes only where ignoring the result is a bug: functions returning `nonstd::expected`, factories returning owning handles or `unique_ptr`, and functions returning error or status codes.
- clang-tidy covers all of `src/` minus the clang-format exclusions (`3rdparty/`, `simd/detail/`, `math/mcadams/`, `tests/vcl.geometry/ref/`).
- The gate is a GitHub Actions workflow next to the clang-format check, with clang-tidy pinned to 18 like clang-format. It does a full-tree `run-clang-tidy` on one Linux configuration: Release, AVX2, every Linux-buildable backend, with tests, benchmarks, examples and tools. Diff-only checking was rejected because a header change can break translation units outside the diff.

## Alternatives considered

- **Point the stdext aliases at `std::` and keep the names:** this keeps a layer of indirection with no remaining purpose and hides which standard type is in use.
- **Drop abseil entirely:** this needs replacements for `Span` and `InlinedVector` that C++17 doesn't provide, for no behavioural gain.
- **Enable every `modernize-*` check:** several checks (`use-auto` everywhere, `avoid-c-arrays`, `return-braced-init-list`, blanket `use-nodiscard`) fight the SIMD code or make it harder to read.
- **Leave clang-tidy opt-in only:** nothing would stop the old patterns from coming back.

## Consequences

- Code built against VCL breaks where it used `stdext::optional`, `stdext::any`, `stdext::string_view` or the compatibility macros.
- A new CI job needs a configured build (Conan install plus a compile database) to run clang-tidy.
- Adding a check to the curated check set means fixing the whole tree first.
