# Source credits and licensing

The [MIT license](LICENSE) covers the Winding Join code. The research figures, derived data, sample outputs and tables use the terms of their sources. The [Vesuvius Challenge data page](https://scrollprize.org/data) specifies [Creative Commons Attribution–NonCommercial 4.0](https://creativecommons.org/licenses/by-nc/4.0/) unless an asset states otherwise. Please retain the credits with any reuse. This work makes local geometric transformations, CT sections, model predictions, illustrations and summary measurements from those sources. The upstream teams have not reviewed or endorsed the results.

## Scans, meshes and reference predictions

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker and W. Brent Seales. *Vesuvius Challenge – CT Scans of Herculaneum Papyri*. [Vesuvius Challenge](https://scrollprize.org/data).

- [Sheetwalk, scrolls-1.1.0](https://github.com/musicowololo-source/sheetwalk/releases/tag/scrolls-1.1.0), released by musicowololo-source. We use its coordinate grids and, optionally, source confidence and certificate images. Its [documentation](https://github.com/musicowololo-source/sheetwalk/tree/scrolls-1.1.0) describes the upstream unwrapping. The three archive digests are in [windings.py](examples/windings.py).
- The Challenge's masked level-zero volumes are PHerc. 211, `20250821151803` at 9.362 µm, and PHerc. 1447, `20250521151220` at 8.64 µm. [read_ct.py](examples/read_ct.py) gives their open-bucket paths. It extracts and interpolates local blocks, keeps the support mask and records hashes for the blocks used.
- PHerc. 211 uses the published three-line surface `20261028201525-crop1711-lines123-v9` associated with Priyank Aranke's First Letters work. PHerc. 1447 uses `20260928183144-w060`. The comparison renders come from the accompanying Reader v3 and Reader v4 TIFFs in the public bucket. The [reference manifest](examples/reference_files.json) specifies the exact paths and SHA-256 digests. These are previously published controls.
- See [the PHerc. 211 control](results/0211/control.png), [the PHerc. 1447 control](results/1447/control.png) and the [benchmark](BENCHMARK.md) for how the images were sampled, masked and compared. CT display contrast uses the first and 99th percentiles. Numerical ink comparisons use the underlying scores.

## Software and ink models

- [ScrollRead](https://github.com/phantom755/scrollread/tree/f167a1db886796084370361e2ea4011c3ff731ba) supplies the original whole-scroll layout, measured reference maps for the placement experiment and the inference code used for the optional CT controls. The original layout takes the full surface as input. The separate comparison with translations and rotations uses the same withheld rows as the local fit.
- [Argus v3](https://huggingface.co/ruiconte/argus-v3/tree/dc8eaad65adda3722a8c57d93fb5cb98811e845b) by ruiconte, and [Rectina m6](https://huggingface.co/evilaliv3/rectina/tree/237afe255f8bc31ba10c8e8b2f751cba47ba4b70) by evilaliv3, based on the Challenge's ink readers. [read_ink.py](examples/read_ink.py) checks the two weight digests before use. We run these existing models without retraining. Their original terms apply.
- The geometry and correspondence algorithms here use NumPy and SciPy. TIFF I/O uses tifffile, with imagecodecs for compressed inputs. The example figures use Matplotlib.

OpenAI Codex wrote and tested this implementation for the repository owner. It has not had a line-by-line human review. Use the source indices, fixed tests and CT examples to check the results before relying on any particular join.
