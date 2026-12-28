# Winding Join

**Follow a passage across two overlapping winding maps.** Winding Join makes a small, continuous `tifxyz` surface where two charts cover the same papyrus. Every exported point links back to one of the two inputs. Where the charts disagree or end, the output retains a hole or declines the join.

**New in 0.2.0** — [Fit a curved seam or aim for a point](#optional-faster-placement-and-a-crossing-near-a-chosen-point), [sample three-corner edges](UPDATES.md#recover-support-at-an-edge), or [compare registered ink](UPDATES.md#check-ink-after-alignment). On 264 comparable pairs outside development, the curved fit cut median placement error by **44.3%** relative to the original local fit. It remains optional. [Measurements and limitations](UPDATES.md) · [Pair-level data](examples/placement.csv)

A single placement of two flat maps can line up the top of a column and miss the bottom by millimeters. On PHerc. 211 a local fit reduced typical placement error from **2.83 mm to 0.26 mm** against ScrollRead's whole-scroll overview. The comparison withheld strips of the surface during fitting. It measures where the same physical points land on a map. It cannot determine which letters those points contain.

![Side-by-side comparison of overview and local placement at the same two cuts](results/paired.png)

*Follow the turquoise dots. The right side of each passage moves while the left side and the source ink model stay fixed. The gaps in this illustration measure agreement of the two fitted surfaces at the selected cut. They differ from the errors on withheld strips. [How the comparison works](BENCHMARK.md#the-same-cut-under-two-placements)*

![PHerc. 211 paper fibers, the joined and published contours on the same CT section, and three ink maps](results/0211/control.png)

*PHerc. 211, winding 19 to 18. A known passage makes it possible to compare against a published surface. The two colored traces mark the separate inputs. Gray gaps in the ink comparison have no common support. See the [second example on PHerc. 1447](results/1447/control.png) and [limits of both controls](BENCHMARK.md#ct-and-ink-controls).*

## Try it without a download

Clone this repository and enter its directory. Use a fresh Python environment, preferably Python 3.12. The join itself runs on a CPU. The example below generates two curved surfaces and a hole, exports a local mesh and checks it against the inputs.

```sh
python -m pip install ".[examples,test]"
python examples/synthetic.py work/demo
winding-join inspect work/demo/left work/demo/right --voxel-um 9.362
winding-join join work/demo/left work/demo/right --voxel-um 9.362 --row 62 --width-mm 28 --height-mm 14 --out work/patch --maps work/demo/left.tif work/demo/right.tif --pixels-per-node 1
winding-join verify work/demo/left work/demo/right --voxel-um 9.362 --out work/patch
python -m pytest -q
```

`python -m windingjoin` works in place of `winding-join`. Each join needs a new output directory. To see a refusal, make a second example with `python examples/synthetic.py work/apart --separate` and try the same join with its two surfaces. That example moves one surface half a grid step through the papyrus.

## Optional faster placement and a crossing near a chosen point

Install with `python -m pip install ".[fast]"` to enable `--method quadratic` on `inspect` and `join`. The default is `classic`, which reproduces the examples and figures in this guide. The accelerated solver fits curved local displacements, limits the separation along either surface normal to one tenth of a grid step and applies the same source checks during export. The first call can take longer while Numba compiles the solver. Use a writable cache.

The synthetic example above also contains a point in the overlap near row 62 of the right grid. Request a crossing near that point, then verify the saved files.

```sh
python -m windingjoin join work/demo/left work/demo/right --voxel-um 9.362 --row 62 --method quadratic --target-xyz 2856.67 1522.75 856.13 --radius-mm 0.5 --out work/target
python -m windingjoin verify work/demo/left work/demo/right --voxel-um 9.362 --out work/target
```

Give X, Y and Z in the shared CT frame, in voxels. The radius is a physical distance in millimeters. Both ends of at least one crossing edge must lie inside it. The verified example reports about 0.21 mm. The native right row remains required to locate the overlap. Omit both target options for a free crossing. A refused crossing leaves a gap for review. This check tests the geometry of a seam and cannot establish that a mark is writing.

## Reproduce the PHerc. 211 mesh

The first command downloads a pinned [Sheetwalk release](https://github.com/musicowololo-source/sheetwalk/releases/tag/scrolls-1.1.0) archive, checks its SHA-256 digest and extracts only the requested pair. Allow space for the whole download even with `--pair`. To reuse a local archive, add `--archive PATH`.

```sh
python examples/windings.py 0211 work/inputs --pair 19
winding-join inspect work/inputs/PHerc0211/windings/w019 work/inputs/PHerc0211/windings/w018 --voxel-um 9.362
winding-join join work/inputs/PHerc0211/windings/w019 work/inputs/PHerc0211/windings/w018 --voxel-um 9.362 --row 423 --width-mm 34 --height-mm 14 --carry-quality --out work/211
winding-join verify work/inputs/PHerc0211/windings/w019 work/inputs/PHerc0211/windings/w018 --voxel-um 9.362 --out work/211
```

Open `work/211/mesh` in a `tifxyz` reader with the matching CT volume. The [reproduction guide](BENCHMARK.md) gives commands to render the fibers, inspect an XY section, run ink models and evaluate all three scrolls.

## Choose and check a join

1. Select two surfaces tracing **the same sheet** in the same isotropic CT coordinate system. Order them left to right as the reader would see them. Each directory needs `x.tif`, `y.tif`, `z.tif` and `meta.json`. Positions are in voxels and the metadata scale is mesh intervals per CT voxel. Both charts must have the same scale.
2. Supply the physical CT pitch in micrometers. Default orientation follows the examples. Both charts are mirrored horizontally for matching, with native rows retained. `--native-columns` skips that flip. `--reverse-rows` flips both row axes. Pass the same flags to `verify`. The exported grid returns to the orientation of the left input.
3. Run `inspect`. It tries the lower quartile, median and upper quartile of matched rows. Choose a zero-based row in the **original right mesh**, even when reversing rows. Width and height are in millimeters. They default to 42 × 18. A refusal is useful evidence that the selected location lacks a reliable crossing.
4. Run `join`, then `verify` with the original surfaces. Inspect the raw CT across the cut before drawing a conclusion. Source grids can both follow a wrong layer. A valid geometric join cannot repair that error.

A completed command exits with 0. An invalid argument or file returns 2. A geometric refusal returns 3. The optional map step runs after the mesh is verified and reports a separate failure if sampling fails.

## Where each output point came from

| File | Interpretation |
| --- | --- |
| `mesh/{x,y,z}.tif` and `mesh/meta.json` | CT coordinates, with −1 for missing nodes. The mesh is ready for a new surface render. |
| `source.tif` | Source chart for each node. 0 means missing, 1 left, 2 right. |
| `source.npz` | Arrays `row`, `column` and `owner`. Fractional indices address native source meshes. Use `numpy.load(..., allow_pickle=False)`. |
| `seam.csv` | Samples from both surfaces along the crossing. Includes offsets in CT coordinates and separation. |
| `report.json` and `verification.json` | Placement, support, geometric checks and reconstruction errors. Rerun `verify` after moving the files. |
| `source-confidence.tif` and `source-certificate.tif` | With `--carry-quality`, corresponding nearest native values where present on both inputs. 255 means absent. These describe the source points only. |
| `values.tif` | Optional scalar map sampled at mesh nodes. NaN means unavailable. |

To sample an existing image, pass `--maps LEFT_TIF RIGHT_TIF --pixels-per-node N`. Use native, single-plane TIFFs. Image coordinates are `N × mesh_index − center` along each axis. The default `--center 0` places the first pixel at the first mesh node. The default `--no-data 0` excludes zeros. Set `--no-data none` when zero is meaningful. For full resolution, render the CT from the output mesh instead of treating the node map as a dense image.

## How well does it work?

![Distributions of placement errors by scroll, and join acceptances](results/placements.png)

The local fit improved placement on **277 of 279** eligible winding pairs. Another 60 pairs lacked sufficient support for this test. With the 15 development pairs excluded, the count was 262 of 264. In a separate export test, 734 of 837 requested windows passed the safety checks. A successful export sometimes covers only part of a window.

The [benchmark and reproduction guide](BENCHMARK.md) describes what was held out, which pairs got worse, the difference between placement and export, and how the controls were selected. The repository includes the full per-pair and per-window tables. It contains no claim of a new reading.

## Credits and license

The implementation is released under the [MIT license](LICENSE). The data, derived figures and numerical tables have separate [source credits and usage terms](SOURCES.md). Winding Join builds on the winding surfaces released by [Sheetwalk](https://github.com/musicowololo-source/sheetwalk), the [Vesuvius Challenge](https://scrollprize.org/data) volumes and published surfaces, and a comparison against [ScrollRead](https://github.com/phantom755/scrollread). No model checkpoint or raw CT volume is bundled.
