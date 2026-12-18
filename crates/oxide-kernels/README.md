# oxide-kernels

## Purpose

`oxide-kernels` compiles the workspace `metal/**/*.metal` sources into one embedded `default.metallib` and exposes that library plus its source digest to the rest of the workspace.

## Responsibilities

- Discover and sort every `.metal` file under the workspace `metal` directory.
- Compile each source with `xcrun -sdk macosx metal -c -O2` and link the archives with `xcrun -sdk macosx metallib`.
- Embed the resulting bytes into the crate as `METALLIB: Option<&[u8]>`.
- Compute the 64-bit FNV-1a digest of the sorted shader source bytes and expose it as `DIGEST` and `OXIDE_KERNEL_DIGEST`.
- Stay buildable on machines without the full Metal toolchain by emitting `METALLIB = None` and a zero digest.

## Architecture

The crate has no runtime dependencies. Its `build.rs` performs all discovery and compilation. Generated `metallib.rs` in `OUT_DIR` defines the library static, and `src/lib.rs` includes it at compile time. Kernels are looked up by name from the embedded library at runtime; there is no per-kernel Rust wrapper in this crate.

`build.rs` also writes the sorted source list and digest into `OUT_DIR` for build diagnostics. The checked-in `kernels.lock` at the repository root is maintained by `cargo xtask digest`, which repeats the same sorted-path FNV-1a calculation without needing a build.

## Directory Structure

```text
crates/oxide-kernels/
  Cargo.toml
  build.rs       shader discovery, compilation, digest, generated includes
  src/lib.rs     DIGEST, METALLIB, available(), digest parsing tests
```

Shader sources live outside the crate in [metal/README.md](../../metal/README.md).

## Important Files

- `build.rs`: walks `../../metal`, invokes `xcrun`, writes `metallib.rs`, records digest and source paths.
- `src/lib.rs`: public `DIGEST`, `METALLIB`, `available()`, and digit parsing tests.

## Core Concepts

- Embedded metallib: all shaders compile into one library, so consumers load the library once and look up pipeline functions by name.
- Digest: FNV-1a offset basis `0xcbf29ce484222325` and prime `0x100000001b3` over the bytes of sorted shader files. A zero digest means no compiled library is present.
- Toolchain tolerance: missing `xcrun` or a shader compile failure becomes a Cargo warning and a stub include. The workspace still builds for non-GPU work.

## Execution Flow

1. Cargo runs `build.rs`, which discovers and sorts all `metal/**/*.metal` sources.
2. Each source is compiled with `xcrun metal -O2` and linked into an embedded metallib.
3. The build computes the FNV-1a source digest, emits the generated Rust include, and exposes it as `DIGEST` and `METALLIB`.
4. `oxide-metal::Library` loads the embedded bytes at runtime, and callers resolve kernels by name.
5. If the Metal toolchain is unavailable, the build emits an unavailable stub so non-GPU crates can still compile; kernel consumers must check `available()` or fail at lookup.

## Public Interfaces

- `pub const DIGEST: u64`
- `pub static METALLIB: Option<&[u8]>`
- `pub const fn available() -> bool`

`available()` is true exactly when a compiled library is embedded (`DIGEST != 0` in normal builds).

## Internal Dependencies

- No Rust crate dependencies.
- Build-time external tools: `xcrun metal` and `xcrun metallib` from the macOS/Xcode toolchain.

## Consumers

- `oxide-metal::Library` loads `METALLIB` bytes through DispatchData.
- `oxide-ops` and tests load named functions from that library.
- `oxide-cli` and `xtask` diagnostics inspect kernel availability and digest.
- `oxide-engine` uses the compiled shaders indirectly through `oxide-ops` and its own kernel bindings.

## Invariants and Constraints

- Source collection is recursive and sorted by full path, making compilation order and digest deterministic.
- The digest must match `kernels.lock`; `cargo xtask digest --check` enforces this and CI runs it.
- Build script reruns when `../../metal` or `build.rs` changes.
- Compilation failure is tolerated for non-GPU builds but must be treated as unavailable by callers that require kernels.
- `unsafe_code` is denied.

## Extension Points

- Add or edit `.metal` files under `metal/`; the build picks them up automatically. Run `cargo xtask digest` to refresh `kernels.lock` after source changes.
- Consumers address new kernels by function name through `oxide-metal` library lookups. A typed signature manifest is mentioned as future work in source comments and is not implemented.

## Testing

- Unit tests in `src/lib.rs` verify hex digest parsing and that `available()` matches a non-zero digest.
- `cargo xtask digest --check` validates the source lock independent of compilation.
- Kernel behavior is tested through `oxide-ops`, `oxide-engine`, and example binaries rather than this crate.

## Implementation Notes

`build.rs` reports the compiled source count and bytes as Cargo warnings. The generated library path is passed through `OXIDE_METALLIB`; an unavailable build writes a `METALLIB = None` include. Keep the digest implementation in `build.rs` and `xtask` synchronized if the hash format ever changes.

## Related Documentation

- [Root README](../../README.md)
- [metal/README.md](../../metal/README.md)
- [oxide-metal](../oxide-metal/README.md)
- [oxide-ops](../oxide-ops/README.md)
- [xtask/README.md](../../xtask/README.md)
