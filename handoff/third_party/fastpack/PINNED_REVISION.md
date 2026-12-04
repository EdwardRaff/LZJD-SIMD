# Pinned fast-pack dependency

- Repository: <https://github.com/fast-pack/SIMDCompressionAndIntersection>
- Commit: `b809f38b57fa65384166c7c1d83056395a1ff3e5`
- License: Apache License 2.0; see `LICENSE` in this directory.
- Bundled files: `include/intersection.h`, `include/common.h`,
  `include/platform.h`, `include/neon_sse.h`, and `src/intersection.cpp`.

The bundled `src/intersection.cpp` includes the safety fix recorded in
`../../patches/fastpack-avx2-oob.patch`. The upstream AVX2 V1 tail read an
element before checking that its index remained in bounds in two locations.
The patch moves each check before its read, matching the safe SSE control flow.

To reconstruct from upstream instead of using the bundled copy:

```sh
git clone https://github.com/fast-pack/SIMDCompressionAndIntersection.git
git -C SIMDCompressionAndIntersection checkout \
  b809f38b57fa65384166c7c1d83056395a1ff3e5
git -C SIMDCompressionAndIntersection apply \
  ../patches/fastpack-avx2-oob.patch
```
