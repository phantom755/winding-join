# What was tested

The join has two jobs. It needs to place the second chart where the first one leaves off. It also needs to make a mesh that a CT renderer can use. The first experiment withholds portions of each chart to measure displacement. The second builds actual windows using all the available coordinates. An optional third test compares ink predictions at corresponding positions. These answer different questions.

## Placement on withheld strips

All 342 input charts come from the [same Sheetwalk release](SOURCES.md), in descending winding order. That gives 339 adjacent pairs across three scrolls. Within each pair we use the right mesh as the query and the left mesh as the destination. The units below are millimeters.

| Scroll | Eligible / all | ScrollRead layout | Better global fit | Local rigid | Local affine with fallback | Local 90th percentile |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [PHerc. 211](results/0211/placements.csv) | 75 / 93 | 2.833 | 1.340 | 0.386 | **0.258** | 1.383 |
| [PHerc. 1447](results/1447/placements.csv) | 102 / 118 | 2.332 | 1.850 | 0.310 | **0.190** | 1.493 |
| [PHerc. 139](results/0139/placements.csv) | 102 / 128 | 0.745 | 0.546 | 0.123 | **0.069** | 0.238 |

Each cell is the median across eligible pairs of the per-pair median displacement. The last column uses the per-pair 90th percentile instead. That upper tail matters. A median near 0.2 mm can coexist with errors above a millimeter on the very same pair.

1. Find overlapping coordinates near facing boundaries in the original CT. For each right-grid query, search up to three nearby left-grid points, estimate a subpixel location in the local tangent frame, then check the 3D residual by interpolation. Keep a single match with normal cosine above 0.91 and residual below 0.12 mesh steps. No model or ink values enter this process.
2. Group right-grid rows into strips approximately 8 mm high. Hold out every fourth strip, advancing the fold four times. For each held strip, estimate a map from the other strips. The coordinate matches define what is measured. The fitting step never sees the correspondences inside that strip.
3. Compare with the original `whole.laid_out` offsets from ScrollRead, which have access to the full geometry. Include a translation, a rotation with translation, and a local rigid fit estimated on the same training strips. “Better global fit” takes the lower per-pair median of the first two fitted alternatives.
4. Fit a regularized local affine displacement using robust reweighting and a Gaussian scale of 2.8 mm. Retain the local rigid prediction wherever the affine fit is unsupported. The same locations contribute to every method. Require at least 250 evaluated matches, coverage of 40% of all matches and 80 distinct matched rows. This excludes 60 pairs, which remain in the tables.

There were 3,100,779 evaluated matches, including 217,800 rigid fallbacks. Nearby points and adjacent pairs are correlated. Count pairs as a descriptive measure, without treating the matches as independent observations. The local estimate lowered the median error on 277/279 pairs versus the full layout, 278/279 versus the better global fit and 268/279 versus local rigid placement. Both regressions against the layout were on PHerc. 1447. At w091–w090 the median rose from 0.696 to 0.709 mm. At w003–w002 it rose from 1.838 to 2.468 mm.

The outer winding numbers divisible by five on PHerc. 211 were the development subset. Fifteen eligible pairs helped select the fit. Removing them leaves **262/264** wins versus the full layout. An earlier version had also been measured on PHerc. 1447. PHerc. 139 was new to the placement study. Shared upstream geometry can carry shared errors. Matching two wrong surfaces still gives a small residual.

## Can a renderer use the result?

For each eligible pair we requested 42 × 18 mm around the 25th, 50th and 75th percentiles of distinct matched rows. A rejection stayed in the denominator. The exporter reverses the mapping to express a sample on the right input in the coordinate frame of the output. It recenters the local fit on nearby correspondences and tapers the correction away from the overlap with a 9 mm scale. It chooses a path through the usable overlap and keeps a single source for each node.

A crossing requires support on both charts at both endpoints. The mismatch there must be below 0.32 mesh steps overall and below 0.14 steps along the normal, with normal cosine above 0.91. Unsafe nodes are removed. The retained surface must be connected, span both inputs, cross on at least a quarter of the requested rows and have a crossing within 1 mm of the request. See [patch.py](windingjoin/patch.py) for the full checks and [io.py](windingjoin/io.py) for verification of saved outputs.

| Scroll | Windows accepted / requested | Pairs with an accepted window | Supported nodes |
| --- | ---: | ---: | ---: |
| [PHerc. 211](results/0211/windows.csv) | 187 / 225 | 72 | 4,453,669 |
| [PHerc. 1447](results/1447/windows.csv) | 269 / 306 | 101 | 7,216,364 |
| [PHerc. 139](results/0139/windows.csv) | 278 / 306 | 98 | 6,734,641 |
| Total | **734 / 837** | **271** | **18,404,674** |

The batch test built windows in memory and checked 87,066 edges between sources. It exercised geometric support, source reconstruction and step lengths. The two examples below also went through actual TIFF export, file verification and CT rendering. The windows overlap. Summing their nodes would overstate unique papyrus coverage.

Use this real refusal to check the guard against incompatible orientations. Expect exit code 3.

```sh
python examples/windings.py 0139 work/negative --pair 11
winding-join join work/negative/PHerc0139/windings/w011 work/negative/PHerc0139/windings/w010 --voxel-um 9.596 --row 831 --out work/declined
```

## The same cut under two placements

![Reader v3 scores sampled from the same two input charts at different relative positions](results/paired.png)

To isolate the geometry, fix the successful cut and the left chart. On the right, sample first using the whole-scroll offsets and then using the local fit. Map each side separately into the published Reader v3 image at its own physical coordinates using the projection and support limits below. No line connects the two sets of CT points in the baseline. The left samples are identical. Missing support may differ on the right. These are diagnostic views, not screenshots of ScrollRead's compositing logic.

The gap labels measure the 3D distance between the two source positions assigned to one display point, at endpoints of the cut where **both placements** have geometric support. This measure uses the fitted location and favors the local exporter by design. It is a continuity check. Its subvoxel results cannot be interpreted as accuracy against real papyrus.

| Accepted windows with common cut samples | Median fraction in common | Overview gap | Local gap |
| --- | ---: | ---: | ---: |
| PHerc. 211, 179 / 187 | 86.0% | 3.147 mm | 0.014 mm |
| PHerc. 1447, 265 / 269 | 92.9% | 2.119 mm | 0.008 mm |
| PHerc. 139, 274 / 278 | 99.0% | 0.692 mm | 0.006 mm |

The table uses the median of the per-window medians. The overview placement had no common endpoint at 16 of 734 accepted windows. Use the withheld-strip study to assess prediction away from the fitted sample.

## CT and ink controls

The example areas are on public passages with existing reference surfaces. Those meshes helped locate useful crossings, so these two examples cannot estimate the success rate across the scroll. Each example covers about 34 × 14 mm. The plots compare the exported surface and the published surface on the same XY section of the original volume. Follow the colored traces, especially near bends. Both inputs can drift onto a neighboring sheet.

### PHerc. 211

![Fibers and section through the join from w019 to w018, with the published contour and ink predictions](results/0211/control.png)

### PHerc. 1447

![Fibers and section through the join from w037 to w036, with the published contour and ink predictions](results/1447/control.png)

We sampled 25 planes of raw CT around each surface. A separate scalar trilinear interpolation check at 231 sampled locations agreed within half a grayscale unit. Repeating the exports in a clean Python 3.12 environment with NumPy 1.26.4, SciPy 1.12 and tifffile 2024.2.12 reproduced all coordinates, source IDs, both CT stacks, support masks and XY sections exactly. This checks the implementation, leaving the anatomical judgment to the reader.

To compare with a published map, project each output node into its reference surface. Test up to six neighbors within one reference mesh step, invert the local tangent coordinates, then interpolate and retain the closest valid prediction. Require a 3D residual below five CT voxels and an absolute normal cosine of at least 0.90. Compare only jointly supported scores. The paired signal averages the logits of Argus v3 at the surface and Rectina m6 four 8.64 µm steps deeper. The reversed control reads the 17 Argus input planes in the opposite order about the same center.

| Within 2 mm of the cut | Close nodes / available | Joint ink nodes | Paired vs Reader v3 | Paired vs Reader v4 | Reversed Argus vs v3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [PHerc. 211](results/0211/reference.json) | 1,596 / 2,284 | 1,593 | 0.897 | 0.843 | 0.232 |
| [PHerc. 1447](results/1447/reference.json) | 728 / 2,151 | 720 | 0.716 | 0.696 | 0.045 |

The score columns are Pearson correlations. The second example has low reference coverage, particularly on the right. **Directly on the cut** in PHerc. 1447 only 65 nodes have comparable ink. The paired result correlates 0.138 with Reader v4 there, below the reversed control at 0.575. Reader v3 gives 0.817 versus 0.243 on those nodes. Treat that crossing as uncertain. These comparisons do not establish a transcription or the accuracy of any model.

## What changes on existing ink maps?

This separate analysis uses the same held-out matches as the placement study. At each right-hand query we compare its measured ink score with the score sampled from the left map at the position predicted by each method. No ink value enters the fit. The primary metric is the mean absolute difference between two scores in [0, 1] on the **same jointly supported sites**. Each pair needs at least 250 such sites covering at least 10% of its evaluation positions. A correlation also requires each map to have standard deviation of at least 0.01.

| Scroll | Lower error / eligible | Layout error | Local error | Layout correlation | Local correlation |
| --- | ---: | ---: | ---: | ---: | ---: |
| [PHerc. 211](results/0211/ink.csv) | 72 / 73 | 0.0825 | 0.0484 | 0.097 | 0.630 |
| [PHerc. 1447](results/1447/ink.csv) | 95 / 101 | 0.1016 | 0.0631 | 0.137 | 0.657 |
| [PHerc. 139](results/0139/ink.csv) | 98 / 98 | 0.1188 | 0.0666 | 0.450 | 0.822 |

Each reported value is the median of per-pair results. Seven pairs had too little common support. There are 2,052,233 scored locations in the remaining 272 pairs, of which 265 improved. Excluding development pairs gives 251/258. Agreement between two predictions on the same papyrus is useful for placing a reading window. A repeated model error would also agree.

## Reproduction

Start at the repository root after the [quick start](README.md#try-it-without-a-download). The examples use normal Python script imports. The commands below keep generated files under `work`. Output directories for meshes, benchmarks and downloaded winding sets must be new. The small synthetic example needs no external data.

### Check the published totals

```sh
python examples/summarize.py
python examples/summarize.py --exclude-development
python examples/plot_results.py work/placements.png
```

`placements.csv` records every adjacent pair, the number of matches and all tested fits. `windows.csv` includes rejected windows and reasons. `ink.csv` records both individual and common support counts. Blank cells indicate missing measurements. The layout JSON files hold the origins in mesh indices and the orientation, pitch and ScrollRead source digests used for the baseline.

### Run the geometric study

After the README's pair download, try one pair with the provided full-layout offsets.

```sh
python examples/benchmark.py 0211 work/inputs/PHerc0211/windings work/single --pair 19
```

For the complete study, download the full coordinate sets. These three commands use the archive checksums from [windings.py](examples/windings.py). The test has no GPU or ink-model dependency. Use `--skip-windows` if only the held-out location test is needed.

```sh
python examples/windings.py 0211 work/all
python examples/windings.py 1447 work/all
python examples/windings.py 0139 work/all
python examples/benchmark.py 0211 work/all/PHerc0211/windings work/rerun/0211
python examples/benchmark.py 1447 work/all/PHerc1447/windings work/rerun/1447
python examples/benchmark.py 0139 work/all/PHerc0139/windings work/rerun/0139
python examples/summarize.py --root work/rerun
```

The geometry tables should agree up to floating-point tolerances. Keep the archive version, pitch and orientation fixed. The separate map columns are generated only if `--maps` is provided.

### Regenerate the CT examples

Build `work/211` as in the README. Make the second example as follows.

```sh
python examples/windings.py 1447 work/inputs --pair 37
winding-join join work/inputs/PHerc1447/windings/w037 work/inputs/PHerc1447/windings/w036 --voxel-um 8.64 --row 716 --width-mm 34 --height-mm 14 --carry-quality --out work/1447
winding-join verify work/inputs/PHerc1447/windings/w037 work/inputs/PHerc1447/windings/w036 --voxel-um 8.64 --out work/1447
```

The next commands request 677 and 895 two-MiB blocks when the cache is empty, about 3.1 GiB combined. Allow additional space for the renders, reference files and a free-space reserve. `--fetch` enables the public downloads. Without it the script reports missing blocks and exits. Stop a download between blocks by putting a file named `PAUSE` in the cache directory. `--local DIR` can use an existing per-volume cache of `cZZZ_YYY_XXX.raw` blocks.

```sh
python examples/read_ct.py 0211 work/211 work/cache --fetch --full
python examples/read_ct.py 1447 work/1447 work/cache --fetch --full
python examples/check_controls.py 0211 work/211
python examples/check_controls.py 1447 work/1447
python examples/ct_view.py work/211 work/211.png
python examples/ct_view.py work/1447 work/1447.png
python examples/references.py work/211 work/refs --fetch --save work/211-geometry.json
python examples/references.py work/1447 work/refs --fetch --save work/1447-geometry.json
```

`check_controls.py` tests the exact numerical arrays, independent of TIFF container metadata. It checks the digest of the block hashes recorded during rendering. The reader can use fewer blocks than the conservative download box. If a comparison fails, check the archived source, library versions, coordinates and rounding. The sampler currently supports only these two volumes with their documented native grid spacing.

### Optional ink comparisons

Use a separate Python 3.12 environment for the additional dependencies if desired. Install Winding Join as above, then install [ScrollRead at the tested commit](https://github.com/phantom755/scrollread/tree/f167a1db886796084370361e2ea4011c3ff731ba). Its downloader also fetches windings. The CT controls use the models from that download and the newly exported meshes above.

```sh
python -m pip install "git+https://github.com/phantom755/scrollread.git@f167a1db886796084370361e2ea4011c3ff731ba"
scrollread get PHerc0211 work/reader
python examples/read_ink.py work/211 work/reader/models/argus-v3.pth work/211/ink/argus3.tif --threads 4
python examples/read_ink.py work/211 work/reader/models/rectina-m6.pth work/211/ink/m6.tif --depth 4 --threads 4
python examples/read_ink.py work/211 work/reader/models/argus-v3.pth work/211/ink/argus3-reversed.tif --reverse --threads 4
python examples/references.py work/211 work/refs --fetch --ink --save work/211-reference.json
python examples/panel.py work/211 work/refs work/211-panel.png
```

Repeat the five `python examples/` commands with `work/1447` in place of `work/211`. The small ink examples use CPU inference. Results can vary slightly with arithmetic and library versions.

After both reference downloads, regenerate the fixed-cut comparison with `python examples/show_placement.py work/inputs work/refs work/paired.png`. It reads the two downloaded input pairs and the published reference data, with no dependency on the locally generated ink scores.

### Optional whole-scroll comparison

To check the baseline independently, recreate its origins from **all** windings of an input. Repeat for each code. The script compares against archived origins and emits the module digests. Use `--origins work/layout-211.json` with `benchmark.py` to substitute a fresh layout.

```sh
python examples/scrollread_baseline.py 0211 work/all/PHerc0211/windings work/layout-211.json
```

The secondary ink test used existing ScrollRead probability maps. These large maps are not bundled. We checked the reduced maps against all 393,584,640 reduced input samples. To replicate this part from scratch, the following commands require substantial computation and data transfer. They are unnecessary for the geometry study. The example uses the reprocessed PHerc. 211 scan with its own fitted scan transform. Keep the default half-size map, both default readers and all windings.

```sh
scrollread fit PHerc0211 sharper work/211-sharper.npz
scrollread read PHerc0211 work/all/PHerc0211/windings work/maps-211 --models work/reader/models --scan sharper --move work/211-sharper.npz
python examples/scrollread_baseline.py 0211 work/maps-211 work/211-maps.npz --maps
python examples/benchmark.py 0211 work/all/PHerc0211/windings work/with-ink/0211 --maps work/211-maps.npz
```

Repeat with PHerc. 1447 and its own `sharper` fit. For PHerc. 139 use its original volume at level 2, omit `fit`, `--scan` and `--move`, and use its own winding folder. A CPU rerun of `scrollread read` needs `--device cpu --slow` and will be slow. Recomputed maps can differ with upstream versions, alignment and numerical precision. The converter reads `Map.read(every=8)`, applies the reading orientation and writes each reduced byte array plus scale and direction metadata. The benchmark samples these maps at their cell centers, treating zero as missing.

See [source credits](SOURCES.md) for input licenses and model sources.
