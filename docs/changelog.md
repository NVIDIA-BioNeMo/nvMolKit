# Changelog

## 0.8.0 - 2026-12-01

### Summary

nvMolKit 0.8.0 adds BitBIRCH clustering, k-means clustering, and exact top-k nearest-neighbor search over fingerprints with `FingerprintSearchIndex`. It also adds support for RDKit 2026.09 in ETKDG conformer generation, including the ETKDGv4 preset and RDKit's all-in-one refinement, and adds DCLV surface and volume properties and EEM partial charges to the 3D descriptor API. This release supports RDKit 2025.09.6, 2026.03.1 through 2026.03.6, and 2026.09.2. It does not support RDKit 2026.09.1, whose installed development headers are incomplete ([rdkit/rdkit#9700](https://github.com/rdkit/rdkit/pull/9700)).

### Contributors
- Bradley Worley (@geekysuavo)
- Eva Xue (@evasnow1992)
- Kevin Boyd (@scal444)
- Siddhardha Nanda (@SID-6921)

### Features
- BitBIRCH clustering of fingerprints with `nvmolkit.clustering.bitbirch`, with optional cluster centroids ([#321](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/321))
- k-means clustering of fingerprints with `nvmolkit.clustering.kmeans`, under Tanimoto or cosine similarity. Requires a GPU of compute capability 8.0 or newer ([#381](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/381))
- Exact top-k fingerprint similarity search with `nvmolkit.similarity.FingerprintSearchIndex`, without forming the full similarity matrix ([#383](https://github.com/NVIDIA-BioNeMo/nvMolKit/pull/383), [#392](https://github.com/NVIDIA-BioNeMo/nvMolKit/pull/392))
- ETKDGv4 support in `EmbedMolecules`, including its Gaussian experimental torsions. Requires RDKit 2026.09 or later ([#365](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/365), [#366](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/366))
- RDKit's all-in-one ETKDG refinement (`useLegacyImplementation=False`) in `EmbedMolecules`, on RDKit 2026.03.4 and later ([#287](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/287))
- DCLV 3D descriptors in `Calc3DProperties`: surface area, polar surface area, volume, van der Waals volume, polar volume, compactness, and packing density, matching RDKit's `DoubleCubicLatticeVolume` ([#373](https://github.com/NVIDIA-BioNeMo/nvMolKit/pull/373))
- EEM partial charges in `Calc3DProperties` (`Property3D.EEM_CHARGES`), matching RDKit's `CalcEEMcharges` ([#376](https://github.com/NVIDIA-BioNeMo/nvMolKit/pull/376))
- RDKit 2026.09 support, including its changes to ETKDG setup ([#364](https://github.com/NVIDIA-BioNeMo/nvMolKit/pull/364), [#384](https://github.com/NVIDIA-BioNeMo/nvMolKit/pull/384))

### Performance Improvements
- Fused Butina clustering is up to 2.4x faster, depending on the dataset ([#385](https://github.com/NVIDIA-BioNeMo/nvMolKit/pull/385))
- GETAWAY 3D descriptors are faster, through a parallel implementation of the leverage clustering behind the ITH and ISH values ([#379](https://github.com/NVIDIA-BioNeMo/nvMolKit/pull/379))
- DFS substructure search no longer allocates partial-match overflow buffers, which only the GSI algorithm uses, reducing its GPU memory use ([#453](https://github.com/NVIDIA-BioNeMo/nvMolKit/pull/453))

### Breaking Changes
- On RDKit 2026.09 and later, `EmbedMolecules` raises `ValueError` for `EmbedParameters` settings it does not implement, instead of ignoring them: `embedForceField=MMFF`, `onlyInitialEmbedding=True`, and `initialEmbeddingMode=INTERNAL_COORDINATE_EMBEDDING` ([#384](https://github.com/NVIDIA-BioNeMo/nvMolKit/pull/384))

### Bug Fixes
- Fix AAP similarity always using every CPU core for descriptor generation. The limit is now set with `AAPMetric(num_threads=...)` ([#368](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/368))
- Fix a crash on Blackwell (sm_100) GPUs in `fused_butina`, and in `fused_leader` and `fused_maxmin` with the AAP metric ([#374](https://github.com/NVIDIA-BioNeMo/nvMolKit/pull/374))
- Fix substructure queries and recursive patterns of 65 to 128 atoms, which made every query in the call return no matches. Queries over the 64-atom limit now raise an error ([#412](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/412))
- Fix `getSubstructMatches` applying `maxMatches` before removing duplicate matches, which dropped unique matches for symmetric queries. Duplicates are now removed first, as in RDKit ([#413](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/413))
- Fix SMARTS bond queries that combine bond orders with AND, OR, negation, or ring terms (for example `-!:`, `=,#`, `-@,=`, `!@;!=`), which gave different matches than RDKit. Unsupported bond queries now raise an error instead of matching any bond ([#429](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/429), [#430](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/430), [#431](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/431))
- Fix low counts and missed matches in `countSubstructMatches` and `hasSubstructMatch` when the GSI search ran out of partial-match storage. These pairs now fall back to RDKit, as in `getSubstructMatches` ([#432](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/432))
- Fix a hang in DFS substructure search on a query with no atoms. Such a query now returns no matches, as in RDKit ([#426](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/426))
- Fix a possible crash when a recursive SMARTS query is shared by concurrent `SubstructLibrary` searches, or used with RDKit while a search is pending ([#427](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/427))
- Fix `randomSeed` having no effect on starting coordinates with `useRandomCoords=True` in `EmbedMolecules`. Starting coordinates now follow the seed ([#411](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/411))
- Fix a crash in `EmbedMolecules` and a race in TFD batches when the same molecule appears more than once in the input. Both now raise an error naming the repeated positions ([#408](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/408), [#410](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/410))
- Fix the order of `output=DEVICE` conformer results, which followed batch completion instead of input order, so `per_molecule()` and `energies` could pair conformers with the wrong entries when a call spanned several batches ([#404](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/404))
- Fix drift in `BatchedForcefield` position constraints and `relative=True` distance constraints over repeated `minimize()` calls. Their reference is now set when the constraint is added, as in RDKit ([#405](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/405))
- Fix the UFF inversion gradient for three-coordinate P, As, Sb, and Bi, which did not match the energy ([#406](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/406))
- Fix TFD batch calls terminating the process on a molecule without conformers or ring information. They now raise the same error as a single-molecule call ([#407](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/407))
- Fix TFD results with `return_type="tensor"` being returned before the GPU finished writing them ([#409](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/409))
- Fix `crossTanimotoSimilarity` and the other cross-similarity functions failing when one input had more than 4,194,240 rows ([#415](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/415))
- Fix Morgan fingerprints and chunked cross-similarity running worker threads on GPU 0 or an unset device instead of the caller's GPU ([#416](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/416))
- Fix a Morgan fingerprint worker error freeing the output buffer while other workers were still writing to it, which could corrupt later allocations ([#414](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/414))
- Fix the first valid call after a CUDA error, such as out-of-memory, failing with that earlier error ([#403](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/403))
- Fix `Device3DResult.dense()` failing with a CUDA index error when a molecule's conformer indices had gaps, as when some conformers were dropped ([#454](https://github.com/NVIDIA-BioNeMo/nvMolKit/pull/454))

### Miscellaneous
- Python wheels are smaller, because CUDA kernels are no longer duplicated across extension modules ([#390](https://github.com/NVIDIA-BioNeMo/nvMolKit/pull/390))
- Python 3.15 wheels for RDKit 2026.09.2 ([#399](https://github.com/NVIDIA-BioNeMo/nvMolKit/pull/399))

## 0.7.0 - 2026-10-15

### Summary

nvMolKit 0.7.0 adds a single-precision mode for force field minimization (MMFF, UFF, BFGS, FIRE) and ETKDG conformer generation, which is roughly an order of magnitude faster on consumer GPUs. It also adds a fused 3D descriptor API, diversity selection (Leader and MaxMin), DISE clustering, an Atom-Atom Path (AAP) similarity metric, a persistent GPU `SubstructLibrary`, and various performance improvements to existing fingerprinting, substructure search, and 3D minimization code.

### Contributors
- Ben Fauber (@bf-nv)
- Eva Xue (@evasnow1992)
- Kevin Boyd (@scal444)
- Matthew Neba (@Matthew-Neba)
- Ohad Mosafi (@ohadmo)

### Features
- Single-precision mode (`precision=PrecisionMode.SINGLE`) for MMFF and UFF force fields, BFGS and FIRE minimizers, and ETKDG distance geometry and ETK stages, available through the MMFF, UFF, `BatchedForcefield`, and `EmbedMolecules` APIs. On consumer GPUs, single precision is roughly an order of magnitude faster than double precision. Validation against RDKit is documented in the 3D minimizers guide ([#266](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/266))
- GPU-accelerated 3D descriptors through the new `nvmolkit.descriptors3d.Calc3DProperties`, which computes a user-selected set of properties in one fused pass over a batch of conformers: PMI, NPR, radius of gyration, shape factors, PBF, WHIM, RDF, MORSE, AUTOCORR3D, USR, USRCAT, and GETAWAY, matching RDKit's `rdMolDescriptors` ([#341](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/341))
- Atom-Atom Path (AAP) molecule similarity via `aap_similarity`, also usable as `metric="aap"` in `fused_leader`, `fused_maxmin`, and `fused_dise`, by @bf-nv ([#303](https://github.com/NVIDIA-BioNeMo/nvMolKit/pull/303))
- Diversity selection with `leader` and `maxmin` for distance matrices, and `fused_leader` and `fused_maxmin` for packed fingerprints or molecules, following RDKit's `LeaderPicker` and `MaxMinPicker` ([#339](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/339))
- Directed sphere exclusion (DISE) clustering with `dise` and `fused_dise`, by @bf-nv ([#339](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/339))
- Standardized clustering and diversity selection APIs. Butina, DISE, Leader, and MaxMin each come in a matrix form, which takes a precomputed distance matrix, and a fused form, which computes distances on the fly so memory grows linearly instead of quadratically. Every fused form accepts any similarity metric (`"tanimoto"`, `"cosine"`, or `"aap"`) and either output mode (`OutputMode.DEVICE` or `OutputMode.RDKIT`), so algorithms, forms, metrics, and output modes combine freely, except that `fused_butina` does not yet support AAP ([#339](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/339))
- Persistent GPU `SubstructLibrary` (`nvmolkit.substruct_library.SubstructLibrary`), the GPU counterpart of RDKit's `SubstructLibrary`. Target molecules are packed and uploaded once, then searched by any number of queries, with multi-GPU storage, asynchronous concurrent queries within a GPU-memory budget, and pattern-fingerprint prescreening ([#350](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/350))
- ETKDG now supports eigenvalue-based initial coordinate generation (`useRandomCoords=False`), matching RDKit's initialization and retry behavior ([#288](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/288))
- Device-side conformer pruning for ETKDG, so `pruneRmsThresh` can now be combined with GPU-resident output, by @Matthew-Neba ([#160](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/160))
- Conformer RMSD supports `alignment_mode="pairwise"` (the default, aligning every pair independently) and `alignment_mode="first-conformer"` (matching RDKit's `GetConformerRMSMatrix`) ([#281](https://github.com/NVIDIA-BioNeMo/nvMolKit/pull/281))

### Performance Improvements
- Per-molecule BFGS minimizer is 10-40% faster, applying to ETKDG, MMFF, and UFF on the per-molecule backend ([#342](https://github.com/NVIDIA-BioNeMo/nvMolKit/pull/342), [#355](https://github.com/NVIDIA-BioNeMo/nvMolKit/pull/355))
- Morgan fingerprint generation is up to 2x faster, through reduced CPU preprocessing and Python transfer overhead ([#267](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/267))
- Tanimoto similarity for queries with few molecules is up to 8x faster ([#284](https://github.com/NVIDIA-BioNeMo/nvMolKit/pull/284))
- Substructure search performance has been improved for queries with repeated recursive SMARTS, since each repeated pattern is now solved only once ([#313](https://github.com/NVIDIA-BioNeMo/nvMolKit/pull/313))
- ETKDG conformer generation is up to 2x faster for batches with a few hard-to-embed molecules, because retries now keep GPU batches full. The default retry budget is also now bounded per molecule instead of scaling with the largest molecule in the input ([#353](https://github.com/NVIDIA-BioNeMo/nvMolKit/pull/353))

### Breaking Changes
- `butina` and `fused_butina` now return a `ClusterDeviceResult` (cluster IDs, centroids, and cluster sizes) by default, or RDKit-format cluster tuples with `output=OutputMode.RDKIT`. The `return_centroids` argument is removed ([#269](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/269))

### Bug Fixes
- Fix `countSubstructMatches` ignoring `uniquify=True`, which returned raw embedding counts that disagreed with RDKit for symmetric queries ([#275](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/275))
- Fix SMARTS hydrogen counts excluding explicit hydrogen neighbors, so queries such as `[CH3]` now match deuterated and explicit-H targets as in RDKit ([#276](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/276))
- Fix plain query atoms (for example from `MolFromSmiles`) being packed as wildcards in substructure search, and route targets with isotopes above 255 or unsupported bond types to the RDKit fallback instead of failing ([#349](https://github.com/NVIDIA-BioNeMo/nvMolKit/pull/349))
- Fix ETKDG exiting early on molecules that fail to embed, which previously could skip scheduled retries and fail more often than RDKit ([#300](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/300))
- Fix float32 division in the Tanimoto similarity kernels using approximate rounding, which could order equal distances differently than RDKit in downstream clustering ([#338](https://github.com/NVIDIA-BioNeMo/nvMolKit/pull/338))

### Miscellaneous
- Improved shared benchmark tooling, including common CLI, timing, result-reporting, and dataset-loading utilities, and RDKit-side deadlines for long-running baselines
- Drastically improved CI coverage, and added back linters and static analysis
- Support for CUDA 13.4 and Rubin GPUs ([#304](https://github.com/NVIDIA-BioNeMo/nvMolKit/pull/304))

## 0.6.0 - 2026-08-13

### Summary

nvMolKit 0.6.0 adds two new GPU-accelerated capabilities: Maximum Common Substructure (MCS) search and a FIRE minimizer option for MMFF and UFF force field optimization. Fused Butina clustering has been rewritten on a pure CUDA backend, making it over 10x faster and removing the Triton dependency, and Butina clustering now supports `reordering=False` and matches RDKit output exactly. Substructure search is up to 2x faster end to end with a new DFS backend. This release supports RDKit 2025.09.1 through 2026.03.5 and includes all fixes from the v0.5.1 patch release.

### Contributors
- Clay Moore (@mooreneural)
- Eva Xue (@evasnow1992)
- Kevin Boyd (@scal444)
- Matthew Neba (@Matthew-Neba)
- Timur Rvachov (@trvachov)

### Features
- GPU-accelerated Maximum Common Substructure (MCS) search via the new `nvmolkit.mcs.findMCS` API. Searches many molecule pairs in one batched call — all pairs of a molecule set, an explicit pair list, or two zipped lists — with configurable atom/bond matching, per-pair timeouts, and a CPU RDKit fallback for oversized inputs. RDKit fMCS options that are not yet supported raise informative errors ([#221](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/221))
- FIRE minimizer as an alternative to BFGS for force field optimization, roughly 2x faster than BFGS for comparable accuracy. Available via `minimizerKind="FIRE"` in the MMFF and UFF optimization APIs and the `BatchedForcefield` API ([#216](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/216))
- Fused Butina clustering rewritten from Python/Triton onto a CUDA backend, keeping the full clustering loop on the GPU. Up to 10x faster and removes the Triton dependency, by @Matthew-Neba ([#226](https://github.com/NVIDIA-BioNeMo/nvMolKit/pull/226))
- Support for `reordering=False` in Butina clustering, matching the RDKit option, by @Matthew-Neba ([#192](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/192))
- Butina clustering results now match RDKit exactly, with deterministic tie-breaking and cluster ordering, by @Matthew-Neba ([#241](https://github.com/NVIDIA-BioNeMo/nvMolKit/pull/241))
- New DFS-based substructure search backend, up to 2x faster end to end, with reduced host-device transfer overhead ([#244](https://github.com/NVIDIA-BioNeMo/nvMolKit/pull/244))
- Conformer RMSD can now return a square distance matrix (`output_format="square"`) for direct use with downstream clustering APIs ([a26ae9c](https://github.com/NVIDIA-BioNeMo/nvMolKit/commit/a26ae9cb9600e69ea015abfa024fac0fd47397c0))
- Performance improvements to conformer RMSD kernels by @mooreneural ([ea09e2d](https://github.com/NVIDIA-BioNeMo/nvMolKit/commit/ea09e2d8291c747b9ccdf4521f89637ebe2c3bb7))
- Reduced per-call launch overhead in similarity computations by @mooreneural ([ea09e2d](https://github.com/NVIDIA-BioNeMo/nvMolKit/commit/ea09e2d8291c747b9ccdf4521f89637ebe2c3bb7))

### Bug Fixes
- All bug fixes from the [v0.5.1 patch release](https://github.com/NVIDIA-BioNeMo/nvMolKit/releases/tag/v0.5.1), covering ETKDG conformer generation, Morgan fingerprints, fused Butina clustering, TFD, SMARTS handling, MMFF/UFF convergence, and pip packaging
- Fix a data race in batched MMFF minimization when a molecule's conformers spanned multiple batches, which could produce incorrect atom typing or crashes at high thread counts ([#236](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/236))
- Fix MMFF failing to parametrize cyclophosphazine-type molecules ([#258](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/258))
- Fix an incorrect sixth-order torsion gradient term in distance geometry minimization ([#217](https://github.com/NVIDIA-BioNeMo/nvMolKit/pull/217))
- CUDA streams belonging to a different GPU are now rejected with a clear error instead of being silently accepted ([#235](https://github.com/NVIDIA-BioNeMo/nvMolKit/pull/235))

### Miscellaneous
- Document fixes for common torch CUDA-backend installation issues with pip, uv, and conda ([#209](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/209))
- New downloadable agent skill teaching LLM coding agents to use nvMolKit, with evals and an NVIDIA skills catalog card ([434440f](https://github.com/NVIDIA-BioNeMo/nvMolKit/commit/434440f))
- (C++) Major CMake / include-path refactor; all includes are now relative to the project root ([#191](https://github.com/NVIDIA-BioNeMo/nvMolKit/pull/191))

## 0.5.1 - 2026-06-24

### Summary

nvMolKit 0.5.1 is a bug fix and quality-of-life release.

### Contributors
- Kevin Boyd (@scal444)
- Eva Xue (@evasnow1992)
- Clay Moore (@mooreneural)

### Bug Fixes
- Fix pip wheels failing to import in minimal manylinux/CUDA containers ([#174](https://github.com/NVIDIA-BioNeMo/nvMolKit/pull/174)).
- Fix incorrect TFD values for molecules with very large conformer sets and avoid invalid values for empty ring-torsion cases, by @mooreneural ([d265234](https://github.com/NVIDIA-BioNeMo/nvMolKit/commit/d265234ca47423a0635c3fe4949086738c10fb08)).
- Fix MMFF/UFF convergence parity with RDKit 2026.03+ for force fields with negative intermediate energies, by @mooreneural ([rdkit/rdkit#9298](https://github.com/rdkit/rdkit/issues/9298)).
- Fix empty Morgan fingerprints when every molecule in a batch exceeded the GPU size buckets ([#195](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/195)).
- Fix rare one-bit Morgan fingerprint mismatches in multi-round GPU batches ([#197](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/197)).
- Fix fused Butina clustering failures on very large inputs ([#194](https://github.com/NVIDIA-BioNeMo/nvMolKit/pull/194)).
- Fix ETKDG cases that incorrectly produced zero conformers for affected molecules ([#202](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/202)).
- Fix disconnected SMARTS queries raising the expected Python error instead of terminating the process with multithreaded preprocessing ([#203](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/203)).
- Fix recursive SMARTS queries with pip-installed RDKit builds ([#208](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/208)).
- Fix brittle Python import orders for MMFF and UFF optimization modules ([#212](https://github.com/NVIDIA-BioNeMo/nvMolKit/pull/212)).

### Miscellaneous
- Clustering and similarity APIs now accept `AsyncGpuResult`, CUDA tensors, CPU tensors, and NumPy arrays consistently ([#207](https://github.com/NVIDIA-BioNeMo/nvMolKit/pull/207)).
- Autotune defaults now search fewer redundant batch sizes and avoid oversubscribing CPU threads ([#179](https://github.com/NVIDIA-BioNeMo/nvMolKit/pull/179)).

## 0.5.0 - 2026-05-13

### Summary

nvMolKit 0.5.0 adds three new GPU-accelerated APIs: Torsion Fingerprint Deviation (TFD), pairwise conformer RMSD, and UFF force field optimization. It also introduces a `BatchedForcefield` Python API for MMFF and UFF with constraints, custom options, and multi-conformer minimization; a low-memory fused Butina clustering path that avoids the O(N²) distance matrix; a Python autotuning framework for the main APIs; and optional device-side output for ETKDG and forcefield optimization. Blackwell / L-class GPUs (including sm_103/B300) are now supported, the supported RDKit range is now 2025.03.1 through 2026.03.1, and nvMolKit is available via `pip install nvmolkit`.

### Contributors
- Kevin Boyd (@scal444)
- Eva Xue (@evasnow1992)
- Alireza Moradzadeh (@moradza)
- Andrei Volgin (@volgin)

### Features
- GPU-accelerated Torsion Fingerprint Deviation (TFD) for batch all-pairs conformer comparison ([#71](https://github.com/NVIDIA-Digital-Bio/nvMolKit/issues/71))
- GPU-accelerated pairwise conformer RMSD matrix computation by @volgin
- GPU-accelerated UFF force field, supporting all options that the new `BatchedForcefield` Python API provides for MMFF ([#114](https://github.com/NVIDIA-Digital-Bio/nvMolKit/issues/114))
- New `BatchedForcefield` Python API exposing per-molecule control over forcefield minimization (MMFF or UFF), and through it custom MMFF optimization options (max iterations, energy/gradient tolerances, non-bonded cutoff) ([#70](https://github.com/NVIDIA-Digital-Bio/nvMolKit/issues/70))
- Distance and position constraints on forcefield optimization (MMFF and UFF) ([#26](https://github.com/NVIDIA-Digital-Bio/nvMolKit/issues/26))
- Multi-conformer minimization in the `BatchedForcefield` API
- `HardwareOptions` support for MMFF minimization, matching the ETKDG hardware-targeting API
- Device-side output for ETKDG and forcefield optimization, allowing GPU tensors to flow between nvMolKit calls without round-tripping through host memory ([#140](https://github.com/NVIDIA-Digital-Bio/nvMolKit/issues/140))
- Python autotuning library for the main APIs (`nvmolkit.autotune`), including ETKDG, forcefield optimization, and substructure search, with configuration serialization ([#141](https://github.com/NVIDIA-Digital-Bio/nvMolKit/issues/141))
- Low-memory fused Butina clustering that computes Tanimoto similarities on the fly with Triton-backed kernels, avoiding the O(N²) distance matrix and enabling clustering of larger fingerprint datasets on a single GPU ([#110](https://github.com/NVIDIA-Digital-Bio/nvMolKit/issues/110))
- Support for Blackwell and L-class GPUs, including sm_103 SASS for B300

### Bug Fixes
- Fix latent stream-ordering bug in the MMFF/BFGS minimizer that could race with subsequent operations ([#172](https://github.com/NVIDIA-Digital-Bio/nvMolKit/pull/172))
- Fix `int32` overflow in substructure pair indexing for batches where `numTargets * numQueries` exceeds `INT32_MAX`, which previously caused out-of-bounds writes in `hasSubstructMatch` and `countSubstructMatches` ([#169](https://github.com/NVIDIA-Digital-Bio/nvMolKit/issues/169))
- Fix shared-memory overflow in the substructure recursive preprocessor caused by an incorrect config setting ([#98](https://github.com/NVIDIA-Digital-Bio/nvMolKit/pull/98))
- Fix empty result handling in substructure search with `uniquify` when all matches were already unique ([#112](https://github.com/NVIDIA-Digital-Bio/nvMolKit/issues/112))

### Miscellaneous
- pip wheel distribution pipeline (`pip install nvmolkit`) with manylinux_2_28 wheels for CPython 3.11-3.14 ([#15](https://github.com/NVIDIA-Digital-Bio/nvMolKit/issues/15))
- RDKit support range is now 2025.03.1 through 2026.03.1
- Validate `batchesPerGpu` in `HardwareOptions` so every consumer gets a clean `ValueError` instead of a cryptic C++ error from the MMFF / ETKDG layer ([#103](https://github.com/NVIDIA-Digital-Bio/nvMolKit/pull/103))
- Validate `neighborlist_max_size` in `butina()` before reaching the GPU ([#104](https://github.com/NVIDIA-Digital-Bio/nvMolKit/pull/104))
- Validate MMFF atom types up front and report every failing molecule instead of hitting a `PRECONDITION` assertion mid-batch ([#106](https://github.com/NVIDIA-Digital-Bio/nvMolKit/issues/106))

## 0.4.0 - 2026-02-23

### Summary

nvMolKit 0.4.0 adds GPU-accelerated substructure searching, optional stream control across Python APIs, and enhancements to Butina clustering.

### Contributors
- Kevin Boyd (@scal444)
- Eva Xue (@evasnow1992)

### Features
- GPU-accelerated substructure search with `hasSubstructMatch`, `countSubstructMatches`, and `getSubstructMatches`. Supports batch queries against batch targets with SMARTS-based query molecules.
- Optional `stream` parameter added to fingerprint generation, similarity, and Butina clustering APIs, enabling explicit CUDA stream control
- Butina clustering now supports optional centroid reporting via the `return_centroids` parameter ([#82](https://github.com/NVIDIA-Digital-Bio/nvMolKit/pull/82))
- Butina clustering performance improved by replacing CPU loops with CUDA Graph conditional nodes ([#72](https://github.com/NVIDIA-Digital-Bio/nvMolKit/pull/72))

### Bug Fixes
- Fix data races when torch operations immediately followed nvMolKit calls on the default stream (Issue [#84](https://github.com/NVIDIA-Digital-Bio/nvMolKit/issues/84)). Operations now correctly use the current stream or an explicit `stream` parameter ([#36](https://github.com/NVIDIA-Digital-Bio/nvMolKit/issues/36)).
- Fix `setup.py` compatibility on some Python versions and rework CUDA target detection ([#68](https://github.com/NVIDIA-Digital-Bio/nvMolKit/pull/68))

## 0.3.0 - 2025-12-12

### Summary

nvMolKit 0.3.0 adds Butina clustering support, improved performance to MMFF relaxation and conformer generation, and increased compatibility with libraries and compilers.

### Contributors
- Kevin Boyd (@scal444)
- Eva Xue (@evasnow1992)
- Xuangui Huang (@stslxg-nv)

### Features
- Butina clustering API enabled, using distance matrix input. On an H200 GPU, speedups of 400-1000x can be achieved on datasets up to 60k molecules
- Improvements to BFGS minimizer. Up to 5x speedup compared to nvMolKit v0.2 on batches of small molecules (<20 atoms), with ~10-20% speedup in the general case. Applies to both MMFF relaxation and conformer generation.
- Conda-forge releases now support RDKit versions 2024.9.6 to 2025.9.3

### Bug Fixes
- Fixed a bug where synchronizations on the wrong stream could lead to data races in tests (Issue #28)
- Fixed several areas where a memcpy could go out of scope before completing (Issue #28, Issue #29)
- Fixed a bug where ETKDG would exit early with small CPU counts due to an incorrect identification of resource mis-configuration (Issue #31)

### Miscellaneous
- (C++) Added support for CUB/CCCL > v2.8
- (C++) Added support for externally specified CCCL
- (C++) Added support for CUDA 13.0

## 0.2.0 - 2025-10-24

### Summary

nvMolKit 0.2.0 comes with significant usability and feature-completeness improvements to existing functionality. It is also
the first release to have a [conda-forge release](https://anaconda.org/conda-forge/nvmolkit).

### Contributors
- Kevin Boyd (@scal444)
- Eva Xue (@evasnow1992)
- Ignacio Pickering (@ignaciojpickering)

### Features
- Add memory-segmented cross-similarity code, enabling larger datasets on systems with limited GPU memory ([#13](https://github.com/NVIDIA-Digital-Bio/nvMolKit/pull/13))
- Support conformer deduplication in ETKDG conformer generation ([#14](https://github.com/NVIDIA-Digital-Bio/nvMolKit/pull/14))
- Allow molecules > 256 atoms in conformer generation and MMFF optimization ([#16](https://github.com/NVIDIA-Digital-Bio/nvMolKit/pull/16))
- Enable all combinations of (ET)(K)(DG) in conformer generator ([#17](https://github.com/NVIDIA-Digital-Bio/nvMolKit/pull/17))

### Bug Fixes
- Fix compilation error on C++ build with target=native on Hopper architecture GPUs. ([#6](https://github.com/NVIDIA-Digital-Bio/nvMolKit/pull/6))
- Fix lack of device-set cleanup in multi-GPU code ([#8](https://github.com/NVIDIA-Digital-Bio/nvMolKit/pull/8))
- Fix bug in fingerprint bool->bitfield packing/unpacking code ([#11](https://github.com/NVIDIA-Digital-Bio/nvMolKit/pull/11))
- Fix integer overflow leading to incorrect allocations in similarity calculation code. ([#20](https://github.com/NVIDIA-Digital-Bio/nvMolKit/pull/20))
- Fix crash in most multithreaded APIs whenever exceptions are thrown inside of OpenMP loop. Exceptions now properly propagated to python ([#18](https://github.com/NVIDIA-Digital-Bio/nvMolKit/pull/18))

### Miscellaneous
- Removed unsupported Bulk Similarity APIs ([#12](https://github.com/NVIDIA-Digital-Bio/nvMolKit/pull/12))

## 0.0.1  2025-09-09

### Summary

Initial release of nvMolKit. Features include:
- Morgan Fingerprints
- Tanimoto and Cosine similarity
- ETKDG conformer generation
- MMFF optimization
