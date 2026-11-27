# Dependencies

Every runtime and development dependency used by `lepa` is listed below with its pinned version, licence, and purpose. No GPL dependencies are used. Any LGPL dependency is explicitly flagged with its linking model.

## Runtime Dependencies

| Name | Version | Licence | Reason |
| --- | --- | --- | --- |
| `MaterialX` | 1.39.5 | Apache-2.0 | Build and validate MaterialX OpenPBR surface graphs (`.mtlx`). |
| `OpenImageIO` | 3.2.2.0 | Apache-2.0 | Deterministic 8-bit/16-bit/float texture map I/O (PNG, TIFF, EXR). |
| `colour-science` | 0.4.7 | BSD-3-Clause | sRGB EOTF transforms, ColorChecker24 references, CIE Delta E 2000 metric. |
| `numpy` | 2.5.5 | BSD-3-Clause | Vectorized image processing, matrix fitting, and 4K texture baking. |
| `scipy` | 1.18.1 | BSD-3-Clause | Graph-cut max-flow seam optimisation, distance-transform UV padding, FFT correlation. Note: Windows binary wheel bundles OpenBLAS (BSD-3-Clause) and GCC runtime (`GPL-3.0-or-later WITH GCC-exception-3.1`). |
| `trimesh` | 5.2.2 | MIT | glTF and OBJ mesh loading, ray-triangle intersection, normal and edge geometry. |
| `rtree` | 1.4.1 | MIT | Spatial R-tree index (`spatialindex` C library, MIT, dynamically linked) for `trimesh` ray casting. |
| `Pillow` | 13.0.0 | MIT-CMU | Image utility helpers and example still rendering/compositing. |
| `rawpy` | 0.28.0 | MIT wrapper / **LGPL-2.1 OR CDDL-1.0** (LibRaw) | **LGPL Flag**: Python MIT wrapper dynamically links `LibRaw` (`raw_r.dll` / `libraw_r.so`, LGPL-2.1 or CDDL-1.0, built without GPL demosaic packs) at runtime via Cython extension to decode camera RAW (DNG) captures to linear RGB. |

## Development and Test Dependencies

| Name | Version | Licence | Reason |
| --- | --- | --- | --- |
| `pytest` | 9.2.0 | MIT | Automated test suite execution. |
| `pluggy` | 1.7.0 | MIT | `pytest` plugin hook framework (transitive). |
| `iniconfig` | 2.3.1 | MIT | `pytest` configuration parser (transitive). |
| `packaging` | 26.4 | Apache-2.0 OR BSD-2-Clause | Version and packaging utilities (`pytest` transitive). |
| `Pygments` | 2.21.0 | BSD-2-Clause | Traceback syntax formatting (`pytest` transitive). |
| `colorama` | 0.4.6 | BSD-3-Clause | Terminal ANSI colour support on Windows (`pytest` transitive). |
