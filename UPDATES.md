# Winding Join 0.2.0

Use [the synthetic example](README.md#try-it-without-a-download) to try a join on a CPU. The original fit remains the default. Install `.[fast]` for the optional curved fit. See [the targeted crossing](README.md#optional-faster-placement-and-a-crossing-near-a-chosen-point) to choose a particular place to cross the overlap.

## What changes on real surfaces

When the registration varies along the passage, a curved displacement can follow it more closely. We compared both local fits on the **same** withheld portions of PHerc. 139, 211 and 1447. Each number below is the median across pairs of the pair's own median Euclidean error on the map, in millimeters. Each pair gets one vote. The first three rows include development cases.

| PHerc. | Eligible pairs | Classic | Quadratic | Improved | Worsened |
|---|---:|---:|---:|---:|---:|
| 139 | 102 | 0.06889 | 0.04258 | 99 | 3 |
| 211 | 75 | 0.25808 | 0.14316 | 75 | 0 |
| 1447 | 102 | 0.19001 | 0.10851 | 101 | 1 |
| All | 279 | 0.17482 | 0.09971 | 275 | 4 |
| Excluding development | 264 | 0.16780 | 0.09345 | 260 | 4 |

Of 339 adjacent pairs, 60 lacked an eligible benchmark. The development flag selects every fifth outer winding of PHerc. 211, including 15 eligible pairs. We held out alternating groups of 8 mm strips in four folds. The comparison keeps the original estimate whenever the new estimator lacks support. This happened at 151,397 of the 2,841,286 evaluated points outside development. The 44.3% reduction applies to the summary statistic above. The [original study](BENCHMARK.md) separately compared classic placement with a whole-scroll overview.

### Will it export a usable mesh?

We requested 42 × 18 mm windows at the 25th, 50th and 75th percentiles of the distinct matched rows of each eligible pair. Across all 837 requests the original algorithm exported 734 and the curved fit exported 750. Outside development the counts were 695 and 708 of 792, with 15 gains and two losses. A read-back check of the 750 exports reconstructed 18,711,833 source locations with a maximum discrepancy below 0.00103 CT voxels. The 87 refusals are still gaps.

An early unrestricted variant worsened normal separation. That observation led to the stricter normal guard on the new exporter. These are follow-up measurements on the same material. On separate reference surfaces the number of common near-seam probes within three CT voxels barely changed, from 1,195 to 1,194 of 1,418 for PHerc. 211 and from 386 to 387 of 1,061 for PHerc. 1447. Better internal alignment alone cannot prove correct sheet identity or better ink detection.

In a warm CPU replay of the 837 requests, including shared preparation, classic took 222.77 seconds and compiled quadratic took 118.98 seconds. This compares two different estimators. The slower implementation of the same quadratic estimator took 288.87 seconds. Timing excludes initial compilation and varies by computer.

### Check the figures

```sh
python examples/summarize.py
```

The [per-pair measurements](examples/placement.csv) need no external dependencies. The 50, 90 and 99 columns are percentiles in mm. The over_3mm columns count positions. An acceptance string records Y or N for each of the three windows in ascending percentile order. Empty entries denote unavailable comparisons. See [source credits and data terms](SOURCES.md).

To rerun a single pair, use a fresh environment from the repository root. The first download retrieves an entire pinned surface archive even for one pair.

```sh
python -m pip install ".[examples,fast,test]"
python examples/windings.py 0211 work/inputs --pair 19
python examples/compare_methods.py 0211 work/inputs/PHerc0211/windings work/pair19 --pair 19
```

For all pairs omit both `--pair 19` options and run each scroll code (0211, 0139, 1447) with its own output directory and corresponding windings folder. [The driver](examples/compare_methods.py) saves the per-pair comparison and per-window export decisions. The published CSV keeps only metrics and those decisions.

## Recover support at an edge

Some boundary cells have three measured corners. The fourth one is missing. The following command saves the supported triangular part of each accepted cell without guessing the absent vertex. It leaves every input unchanged.

```sh
python -m windingjoin.margins work/demo/left work/edges.npz --voxel-um 9.362
```

Use the actual scan pitch. The chart is in native row and column order. Supply `--normals normals.npy` for a native H × W × 3 array facing row cross column. Otherwise the routine estimates normals by measured differences. It rejects extreme stretch, flips and steep disagreement with the face normal. The defaults are conservative heuristics. Inspect the CT for folds or an adjacent sheet.

```python
import numpy as np
from windingjoin.margins import samples

with np.load("work/edges.npz", allow_pickle=False) as data:
    cells = dict(data)
print(len(cells["rc"]), cells["area_mm2"].sum())
for rc, xyz, normals in samples(cells, steps=20):
    # Each triangle contributes 171 strictly interior points in this example.
    print(rc.shape, xyz.shape, normals.shape)
```

`rc` in the file is the zero-based cell origin, `missing` is the absent corner in row-major order (0 to 3), and `vertices` records the three input addresses. The iterator returns fractional chart coordinates, CT XYZ in voxels and unit normals. A replay with supplied normals on 16 real winding grids reproduced the same 18,124 retained triangles and all 3,099,204 sample addresses as a separate stored calculation. Maximum component error relative to its stored coordinates was under 0.008 µm. This measures numerical reproducibility only.

## Check ink after alignment

```sh
python -m windingjoin.ink source.tif target.tif --step-mm 0.18
```

Supply already registered, co-oriented, single-page uint8 TIFFs, each 301 rows by 137 columns. Use four samples per node and the actual **surface node** pitch in mm. Levels 1 through 16 encode increasing ink response and zero marks unavailable samples. The optional `--jacobian` takes four row-major values of the local source-to-target display transform. The JSON response can decline a suggestion or return a small display displacement for review. It never moves the geometry. A resemblance between ink predictions cannot decide which layer a mark came from.
