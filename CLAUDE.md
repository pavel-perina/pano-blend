# pano-blend — Project Context

## What this is
C++23 / OpenCV panoramic image blender. Finds optimal seams via Boykov-Kolmogorov
graph-cut, then composites using Laplacian pyramid (multi-band) blending.
Supports N images. Algorithm reconstructed from SmartBlend (Michael Norel, 2007).
RE docs: `/mnt/c/dev-c/blend/smartblend/` (Windows FS — read-only reference).

## Environment
- OS: openSUSE Leap 16.0 in WSL2
- Compiler: clang++ 19.1.7, CMake 3.31.7, OpenCV 4.10.0
- Git repo + build on Linux FS (cmake/git cannot write to /mnt/c)

## Build
```
cmake -S . -B build -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=Release \
      -DOpenCV_DIR=/usr/lib64/cmake/opencv4
cmake --build build --parallel
ctest --test-dir build # runs GTest suite
```
Windows: `conanfile.txt` + `conan_profile_msvc2026` (MSVC 195, cppstd 23, Ninja).
Unverified: whether conan's generated OpenCVConfig honors
`find_package(OpenCV COMPONENTS …)` and defines `OpenCV_LIBS` — if configure
fails there, link `opencv::opencv_core` etc. directly.

## CLI
```
pano-blend img1.tif img2.tif [img3.tif ...] -o out.tif
pano-blend img1.tif img2.tif -SeamMaskOnly mask.tif   # label map only, no blending
pano-blend img1.tif img2.tif -o out.tif -SeamVerbose   # debug TIFFs
```
- Image positions read from TIFF tags (XPOSITION/YPOSITION), or `-xoff`/`-yoff`
  (may be negative; `tiffio::kNoPos` = INT_MIN is the "not specified" sentinel)
- `-f WxH+X+Y` — canvas geometry; offsets may be negative (`-12` or `+-12` style)
- `-SeamMaskOnly F` — write label map (0=uncovered, 1..N=image index) and exit;
  16-bit gray TIFF (CV_16UC1 label map ⇒ up to 65535 images, guarded in main)
- `-LoadLabelMap F` — blend from a saved label map, skipping seam finding
  (the Pass-1/Pass-2 split of doc/large-panorama-plan.md at the CLI; validates
  canvas size and label range; byte-identical to the direct blend — CLI test)
- `-SeamVerbose` — per-step error/seam/seam_viz TIFFs (named `_<step>_<image>`
  for 3+ images; plain `error.tif` etc. for two),
  plus `labelmap_viz.tif` (label map colorized via a golden-angle OkLCh palette)
  and `labelmap_legend.tif` (swatch + input filename key for that palette)
- `@file` — enblend-style response file (one arg per line, `#` comments, CRLF ok,
  may nest); Hugin uses these on Windows for long command lines
- `-l N` / `--levels[=]N` — pyramid blend levels, validated 1..29 (default 5);
  fillHoles reach `8<<levels` is int64-clamped in blend.cpp for large N
- `-d N` / `--depth[=]N` — output bits per channel, 8 or 16; default is the
  deepest input. 16-bit output carries ~14 bits of pyramid precision (kFixedScale)
- `-w [MODE]` / `--wrap[=MODE]` — parsed (mode word never eaten as a filename);
  wrap blending itself not implemented, warns unless mode is none/open
- `-v` accepted and ignored (enblend compat)
- SmartBlend flags (`-DER`, `-DEC`, `-MinSize`, etc.) accepted with warning

## Pipeline
| Step | Function | Description |
|---|---|---|
| 1 | `labelmap::placementOrder` | Frozen deterministic order: Prim max-overlap spanning tree from the most central image (bbox areas, int64); any permutation is accepted by step 2 |
| 2 | `labelmap::accumulate` | Sequential accumulate: place first image, then N−1 cuts of each newcomer vs a hard-cut mosaic of placed originals; winners take the newcomer's label, losers keep theirs. Label map (CV_16UC1, 0..N) is the memo of the sequence |
| 2a | `seam::computeError` | OKLab ΔE per pixel; computed only inside the newcomer's rect, row-parallel; rest of canvas = `seam::kNoOverlap` sentinel |
| 2b | `seam::findSeam` | Coarse-to-fine BK min-cut seam (8× downsample + 64px band refinement); works crop-local on alpha channels only |
| 3 | `blend::multiBandBlend` | N-image Laplacian pyramid composite via label map; feeds per-image bounding rects, not full canvas |

### Seam-finding invariants (learned the hard way)
- **No pixel overlap ≠ all-zeros mask**: when bounding boxes intersect but opaque
  pixels don't (warped images, transparent corners), `findSeam` must return the
  coverage split — an all-zero mask makes `buildLabelMap` hand image j's territory
  to image i and punches holes in the output.
- **Crop expansion = kScale (8), not 1**: the coarse pass downsamples the crop, so
  a 1px single-image border vanishes at 1/8 scale → no hard T-weights → the coarse
  cut is unconstrained (uniform mask, empty band, `maxFlow` assert on empty graph).
- **Do not add a smoothness epsilon to edge capacities**: zero-capacity edges are
  skipped; where images are identical the seam position is irrelevant to the output.
  A `+1` prior was tried and reverted — it turns identical-content overlaps into
  BK's pathological case (1 s → 33 s on a 1200×3000 overlap).
- `GCGraph::maxFlow()` asserts on an edgeless graph; `graphCut` guards this and
  falls back to coarse mask / img1.

## Key source files
```
src/main.cpp                — CLI parser, pipeline driver
src/labelmap.h / labelmap.cpp — placementOrder (Prim from center), accumulate
                              (sequential label map; per-step debug callback)
src/seam.h   / seam.cpp     — computeError, findSeam (coarse-to-fine), visualizeSeam
src/blend.h  / blend.cpp    — multiBandBlend (N images + label map → 8U/16U BGRA)
src/tiff_io.h / tiff_io.cpp — readTiff (with position tags), writeTiff (libtiff, Deflate)
src/colors.h / colors.cpp   — OKLab/OKLCh conversions (H in degrees)
tests/test_input.cpp        — GTest: validates p1.tif / p2.tif pixel values
tests/test_blend.cpp        — GTest: synthetic in-memory data — halo regression
                              (transparent wedge), 16-bit labels >255 (20x15 grid)
tests/test_labelmap.cpp     — GTest: placement order (center root, ties, area
                              beats index, disconnected), 2-image ≡ pairwise cut,
                              triple-overlap coverage invariants
tests/test_cli.cpp          — GTest: spawns the binary — --version, @response
                              files, -w mode parsing (needs PANOBLEND_BIN def)
tools/tag_tiff.c            — standalone TIFF tag reader/writer
tools/colorize_mask.py      — OkLrCh palette visualization of label maps
```

## TIFF I/O
- `writeTiff()` uses libtiff directly (not OpenCV) for:
  - COMPRESSION_ADOBE_DEFLATE with configurable zlib level (1-9, default 1)
    + PREDICTOR_HORIZONTAL (predictor recovers most of the ratio on photos;
    level 6 cost seconds on big canvases)
  - EXTRASAMPLE_UNASSALPHA tag for 4-channel images
  - BGRA→RGBA channel reorder (OpenCV stores BGR internally)
- The output embeds the first input ICC profile (`outputIccProfile`); pixels are
  never colour-converted, differing profiles only warn
- `readTiff()` reads TIFFTAG_XPOSITION/YPOSITION for canvas placement
- `readTiff()` rejects with a clear error what the scanline reader would
  silently misread: tiled TIFFs, planar-separate layout, non-uint sample formats

## Test data
- `test-data/p1.tif`, `p2.tif` — 405×240 8-bit RGBA (loaded as float internally);
  p2 starts at x=85
- `test-data/mask.tif`, `mask_viz.tif` — label map from 2-image seam (stale:
  8-bit, from an older seam version; current code emits 16-bit and a slightly
  different seam)
- Large test: 3× DSCF photos (5000×3000 each) → 9784×4396 canvas, ~26s
  (pre-optimization figure — re-measure)
- Perf baseline (2026-06, sandbox): 2× 5000×3000, 1200px noisy overlap:
  18.5 s → 14.2 s after crop-local seam/ROI blend/level-1 write
  (computeError 1033→331 ms, blend 3929→2235 ms, write 5221→4118 ms);
  remaining hotspot is the fine-pass BK itself (~5 s on dense-error overlap)

### Memory model (two passes, one image at a time)
- `main` reads headers only (`readTiffInfo`); `accumulate` and `multiBandBlend`
  pull pixels through a `CropSource` and drop each image before the next, so
  every file is decoded twice (strips in parallel to pay for it). Blending
  cannot be merged into the seam pass: later cuts still move territory.
- The mosaic is stored at input depth (8U/16U), lossless because decoding uses
  readTiff's exact scale constant. `graphCut` numbers participating pixels in
  raster order; keep that order, BK's tie-breaking depends on it.
- 9× ~4600×6200 16-bit, 15348×10363 canvas (2026-12): 8.2 → 3.5 GB peak,
  164 → 158 s, output byte-identical; 2.4 GB with Hugin's `-f` ROI.

## OpenCV gotchas
- `imread` always delivers BGR/BGRA regardless of file format
- OKLch H field is in **degrees** (see `convLchToLab` in colors.cpp)
- `cv::detail::GCGraph` is in `<opencv2/imgproc/detail/gcgraph.hpp>`
- `cv::detail::MultiBandBlender` needs `find_package(OpenCV … stitching)`
- `MultiBandBlender` CV_16S path truncates toward zero at every pyramid level
  (and divides by `w + 1e-5`): fed 0..255 it darkens ~1 level, ±11 noise at 5
  levels. We feed ×64 fixed point (`kFixedScale` in blend.cpp); round-trip test
  `PyramidRoundTripIsIdentity` and `BlownOutSkyStaysWhiteAcrossSeam` guard it

## What's next

### Large-panorama / tiled blend → `doc/large-panorama-plan.md`
**Phases 0 and 1 are done.** Phase 1: `labelmap::accumulate` — one frozen
order (Prim max-overlap from center), N−1 cuts, coherent at 3+-image overlaps,
no stored per-pair masks. Phase 0: crop architecture — `placeOnCanvas` is
gone; crops + placement rects flow through accumulate and multiBandBlend.
Images then load one at a time in each pass (`CropSource`), so memory is one
full-canvas mosaic + one image, independent of N. Remaining, in plan order: **Phase 2** remainder
(`-SeamMaskOnly`/`-LoadLabelMap` already split the passes at the CLI; still
open: downsampled seam pass for very large canvases), **Phase 3** apron-tiled
blend executor (also removes MultiBandBlender's full-canvas destination
pyramids, the remaining big buffer besides the mosaic), **Phase 4** pyramidal
BigTIFF output. All designed in **`doc/large-panorama-plan.md`**.

### Performance
Fine-pass `maxFlow` is the hotspot (8–10 s per seam on ~3500×6000 overlaps).
Band-only graph vertices (done) cut its memory but not its time.

### SmartBlend parity (not yet implemented)
1. **Distance error terms (DER/DEC)** — distance-based cost biasing seam toward
   overlap centre. `-DER 0.25` (relative), `-DEC 0.094` (constant).
2. **High-pass delta** — `-HiPassLevel 4` means sigma = overlapWidth/16 Gaussian.
   Do not implement without RE confirmation of exact formula.

### SEM / large-grid (future)
Grayscale 16-bit load (`CV_16UC1/2` → float, intensity diff instead of OKLab) and
the tiled multi-gigapixel path are covered in `doc/large-panorama-plan.md` (Phase 0
prereqs + Phases 3–4). SEM specifics are kept out of the repo docs on purpose.

## SmartBlend RE findings
- **Seam finding**: BK graph-cut, pairwise, with coarse-to-fine multi-scale search.
- **Multiple images**: strictly pairwise sequential, no N-way blending.
- **Pyramid blend**: debug images (DBGP_Pyramid_1/2, DBGP_PyramidBlended) suggest a
  Burt-Adelson pyramid blend exists, but the RE traced call chain concluded hard cut.
  The enclosing function's prologue was never found — a blend pass may have been missed.
  Status: **unresolved**. Our MultiBandBlender covers this regardless.
- Full RE details: `/mnt/c/dev-c/blend/smartblend/08_FinalArchitecture.md`
