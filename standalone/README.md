# Standalone tools

## Area1 outside-control target-calibrated discount (2026-11-27)

```powershell
python -m ACAWLR.standalone.calibrate_outside_control_discount --output ACAWLR/figure/area1_outside_discount_scenario_new
python -m ACAWLR.standalone.verify_outside_control_discount --output ACAWLR/figure/area1_outside_discount_scenario_new
```

Keeps inside-control metal unchanged and multiplies outside-control metal by
`alpha=(target-inside)/outside`. The default target is the historical P>=0.82
full-cell 5295.724280120339 t reference, while the new partial-volume scenario
uses P>=0.60. These are different volume/threshold assumptions. Alpha is an
explicitly target-fitted accounting coefficient, NOT independently validated
geology, calibrated probability, observed mineralization or proven reserves.
Targets requiring an increase outside [0,1] are rejected. Original segment
volume, probability, grade, geometry and conservative report remain untouched.
Exports a separate weighted ledger, per-body table, sensitivity, provenance,
Excel and Word/Markdown. Overlap identity remains unresolved, not scattered ore;
Area2 retains 220.23 t. Optional `--chapter` hashes the original read-only chapter;
`--document-output` requires a new Word path and never overwrites an existing one.

## Area1 mineralized partial-volume recalculation (2026-11-27)

```powershell
python -m ACAWLR.standalone.recompute_mineralized_resources --output ACAWLR/figure/area1_mineralized_volume_new
python -m ACAWLR.standalone.verify_mineralized_resources --output ACAWLR/figure/area1_mineralized_volume_new --chapter "<original chapter.docx>"
```

Uses own-body Sheet10 top/bottom thickness, rather than full logged intervals
or buffered display-cell volume. Integrates fractional Z overlaps in XY blocks;
explicit logged negatives and unknown hole-column portions are not counted.
Positive logged intervals have one mineralized-thickness capacity fixed BEFORE
the P>=0.82 / P>=0.60 comparison. Invalid source records are quarantined, not edited.

The conservative primary policy additionally bounds each body by its control-hole
XY convex hull, intersected with the unchanged P>=0.60 morphology footprint.
Broad thin-model extrapolation outside the hull is a separately reported scenario,
not observed ore and not assumed barren. Thus changes from old full-cell quantities
include BOTH partial-volume correction and an explicit evidence-boundary restriction.
Interpolated thin surfaces/block-center integration remain modeling assumptions,
not geological truth or exact continuous sloping-surface integration. The new
report uses P>=0.60 as its primary scenario, without changing global model/evaluation
configuration. Area2 stays at its archived 220.23 t. No training or chapter edits.

## Current production voxels by orebody and supplemental component

```powershell
python -m ACAWLR.standalone.allocate_production_orebodies --output ACAWLR/figure/production_orebody_allocation_new
```

Uses current source-workbook orebody IDs, accepted own-body closed surfaces and
actual hole intersections as references. Fixes both areas' P0.82 production
voxel selections, predicted grades and whole-area totals. Each voxel receives
one bounded nearest-source identity (default XY100 m / Z5 m), or remains in an
explicit supplemental 26-neighbour component when remote or tied. This is an
interpretive assignment, not a trained orebody label. Supplemental quantities
are already included in the whole-area total, not additions to it; some may
be large unassigned bodies, not just scattered small fragments.

Exports per-body/whole-area Excel and Word tables, per-voxel CSV/NPZ identities,
supplement component ledgers, current whole-hole IDW grade validation, allocation
distance sensitivity and classified slices. Separately integrates exact source
prism/cell overlap volumes to diagnose full-cell overcounting; missing or partial
source bodies make these diagnostics incomplete, not replacement resource totals.
Also contrasts full positive Sheet1 record lengths with reported `mineralized`
thickness, since occurrence geometry must not be mistaken for 100% ore volume.
Does not retrain, change probabilities/grades, clip production quantities to source
geometry, change thresholds or modify the original chapter. Use a new output root.

## Archived per-orebody metal and whole-hole grade validation

To compare the historical Area2 220.23 t surface scenario with current P0.60 /
P0.82 full-voxel estimates and publish the updated Area1 5295.72 t table:

```powershell
python -m ACAWLR.standalone.compare_area2_resource_methods --output ACAWLR/figure/area2_method_audit_area1_table_new
```

Reads the saved archives, current masks/grades and the adopted Markdown material
in `figure/archived_orebody_retrace_20261125`. Requires a new output directory.
Reports threshold nesting, volume/grade differences and changed probability
fields. The Area1 table keeps historical hole-validation diagnostics separate
from its latest whole-area quantity; current per-body quantities remain
explicitly unassigned rather than proportionally rescaling old body amounts.

```powershell
python -m ACAWLR.standalone.retrace_archived_orebodies --output ACAWLR/figure/archived_orebody_retrace_20261125
```

Use a new output directory. Verifies archived hashes, recomputes baseline and
selected-scenario triangle integrals, and replays own-body whole-hole IDW grade
validation. Exports per-orebody MAE/RMSE, holdout coverage, geometry, grade and
metal in XLSX/CSV plus separate Word/Markdown tables. Area2 reproduces 220.23 t;
Area1 reproduces 3049.51 t. These are archived surface-interpretation scenarios,
not full-voxel resource estimates or economic reserves. Area2 O1 has only two
holes, so validation is unsupported; Area1 O4 has only 2/3 holdout coverage.
The separate Area1 P0.83 model estimate 3961.99 t is not an archived body subtotal.
Does not edit the original chapter, change thresholds or train/infer models.

## Unified Area1/Area2 P0.82 resources and separate chapter material

```powershell
python -m ACAWLR.standalone.audit_unified_resources --area1-run ACAWLR/figure/area1_retrain_connected_20261121 --area2-directory ACAWLR/figure/voxel/area2 --chapter "B:\课题组\基于地质约束的人工智能找矿\归档中\第5章.docx" --output ACAWLR/figure/unified_resources_p082_20261125 --document-output "B:\课题组\基于地质约束的人工智能找矿\归档中\第5章_资源量更新文字与表格_统一P082_20261125.docx"
```

Reproduces Area2's archived P0.60 single-area resource result before computing
both areas at P0.82 from unchanged probability, grade and saved geometry. Keeps
P0.60 morphology/depth slices separate; exports exact masks, all-Z 8-neighbour
component XY bounds, actual slice footprint ratios, and Area1 P0.50 volume
fractions with explicit inference/production/full-grid denominators. Produces
Excel/CSV/JSON and new Chinese Word/Markdown insertion material; never modifies
or backs up the original chapter. Refuses existing output paths. Source Area1
and Area2 runs differ, so a common threshold is not a common independent evaluation.

## Threshold-matched production slices and grade surfaces

```powershell
python -m ACAWLR.standalone.render_production_slices --run ACAWLR/figure/area1_retrain_connected_20261121 --output ACAWLR/figure/area1_retrain_connected_20261121/production/production_3d/threshold_render_new --thresholds 0.60
```

Uses the formal run's raw production probabilities, predicted grades and saved
geometry. Each threshold gets its own directory (`p060` by default) containing a
predicted-grade 3-D image and probability depth slices from the identical body
mask. Shared grade color limits come from the original P0.60 body. Slice colors
remain probability, not grade; representative Z levels may differ by threshold.
Saves exact masks, slice counts and input hashes. Historical figures, configured
policies, probabilities, training and resource quantities are not changed by this tool.
The current Area1/Area2 policy separates P0.60 display bodies/slices from P0.82 resource
selection. Use the `p060` output for production morphology; an optional `p080`
output generated with `--thresholds 0.60 0.80` is a diagnostic comparison, not
the adopted display body.

## Reference-style production probability isosurfaces

```powershell
python -m ACAWLR.standalone.render_production_isosurfaces --run ACAWLR/figure/area1_retrain_connected_20261121 --output ACAWLR/figure/area1_retrain_connected_20261121/production/production_3d/isosurface_comparison_20261124
```

Uses the referenced predicted-grade figure's original production probability and
saved geometry, not older area1 results. Matches the green/orange/red P0.50/0.70/0.90
triptych renderer using unsmoothed raw-probability isosurfaces. The original grade
figure selects P0.60; each new panel uses its own explicitly labeled threshold.
Empty high-threshold results remain empty. Saves masks/counts/source hashes without
training, inference, resource recalculation, old-image replacement or policy changes.

## All-observed-sample threshold confusion matrices (descriptive only)

```powershell
python -m ACAWLR.standalone.compare_all_sample_thresholds --run ACAWLR/figure/area1_retrain_connected_20261121 --heldout ACAWLR/figure/area1_independent_threshold_comparison_20261124 --output ACAWLR/figure/area1_all_sample_threshold_comparison_20261124
```

Combines saved TRAIN observed mineralization scores with verified validation/test
scores at fixed P0.60/0.80/0.82/0.83. Requires explicit classification observation
masks, original checkpoint counts and unchanged sources. Exports combined and
individual matrices, split-level metrics and per-sample provenance. Unknown voxels
are not negatives; no geological clipping or new inference/training occurs.
All-sample metrics include training and are descriptive, NOT independent evaluation.
Shared coordinates across splits are audited, retaining split-specific input contexts.

## Compare fixed thresholds on original independent observations

```powershell
python -m ACAWLR.standalone.compare_heldout_thresholds --run ACAWLR/figure/area1_retrain_connected_20261121 --sensitivity ACAWLR/figure/area1_resources_recomputed_20261123/threshold_sensitivity_5000/threshold_sensitivity.json --output ACAWLR/figure/area1_independent_threshold_comparison_20261124
```

Recovers validation/test mineralization scores using frozen best-checkpoint inference,
the original hashed workbook, saved hole assignments and training-only implicit prior.
No training or optimizer is invoked. Requires the archived P0.60 confusion matrix,
sample counts, AUC and AP to reproduce before publishing P0.80/P0.82/P0.83 matrices.
All matrices use the same observed samples without production-geology clipping;
redox predictions and unknown voxels are never substituted for mineralization labels.
P0.60 remains the independent evaluation threshold. Production thresholds are
post-hoc diagnostics, not selected on test performance. Resource quantities are
copied separately from the verified production sensitivity, not from test predictions.

## Publish Area1 resource P0.820 and P0.800 comparison

```powershell
python -m ACAWLR.standalone.publish_production_thresholds --resources ACAWLR/figure/area1_resources_recomputed_20261123 --output ACAWLR/figure/area1_retrain_connected_20261121/production/resource_p082_new --comparison 0.800
```

Area1's current resource policy uses saved production geometry and raw P >= 0.820,
without the historical expanded-band top-1.2% reselection. Independent evaluation
remains fixed at 0.60. The command publishes exact selected masks, Excel/CSV totals,
XY thickness/metal projections, a 3-D comparison and hashed provenance in a new
directory. P0.800 is comparison only; pass `--comparison 0.800` explicitly for
reproducibility. Production morphology and grade/depth-slice figures remain P0.60.
No training, inference, geological rebuild,
probability editing or historical artifact replacement occurs. Model metal retains
full-cell and unvalidated grade-extrapolation limitations; it is not economic reserves.

## Threshold sensitivity on the saved production geometry

```powershell
python -m ACAWLR.standalone.resource_threshold_sensitivity --resources ACAWLR/figure/area1_resources_recomputed_20261123 --output ACAWLR/figure/area1_resources_recomputed_20261123/threshold_sensitivity_new --target 5000
```

Keeps production geometry, probabilities, own-run grades, exclusions and density
unchanged. Exports a fixed-threshold comparison and the closest realizable
threshold to the requested model-metal quantity, keeping tied scores together.
This inverse scenario is not validation-based threshold selection or evidence of
more resources. Tables separately disclose outside-drillhole-support metal and
grade extrapolation. No configuration changes, retraining or previous-result replacement.

## Audit resources against drillhole and grade support domains

```powershell
python -m ACAWLR.standalone.audit_resource_support --resources ACAWLR/figure/area1_resources_recomputed_20261123 --output ACAWLR/figure/area1_resources_recomputed_20261123/support_audit
```

Partitions saved resource bodies and metal into inside/outside production spatial
support, training-only spatial support, assay grade support, grade prediction
validity, production geometry and inference domain. No clipping, refitting,
quantile reselection or alteration of previous estimates. Output includes all
scenario partitions, detailed inherited-policy voxels, XY support comparisons
and stable-input hashes. The different support definitions are not equivalent.

## Recompute resources from saved formal Area1 production

```powershell
python -m ACAWLR.standalone.recompute_production_resources --run ACAWLR/figure/area1_retrain_connected_20261121 --output ACAWLR/figure/area1_resources_new
```

Reads only the selected completed run. No model fitting, inference, geometry rebuild,
or replacement of historical artifacts. Uses own-run conditional predicted grade and
explicit grade validity, density 2.1 t/m3 (override with `--density`), and full-voxel
volumes. Primary output matches saved production geometry at P >= 0.60; P50/P70 and
the saved expanded-band top-1.2-percent rule are separate sensitivity/comparison rows.
Production exclusions are reapplied after expansion. Exports Excel/CSV, body masks,
thickness/metal projections, input hashes, and a JSON audit. Missing grade is not
assigned zero or extrapolated into a total. Model-contained metal, including
unvalidated grade extrapolation, is a diagnostic estimate, not economic reserves.

## Retrain Area1 with implicit weak shape and separate production 3-D products

```powershell
python -m ACAWLR.standalone.retrain_connected_area1 --epochs 80 --output ACAWLR/figure/area1_retrain_new
```

Use a new output directory. Add `--epochs 1 --smoke` for an end-to-end
integration check only, not a scientific result; `--prepare-only` resolves
inputs/configuration without training. The normal run initializes a new model,
keeps whole-hole train/validation/test splits, and derives its implicit weak shape
only from training holes (spatial out-of-fold on training inputs). Shape attraction
is weak and unobserved-only; known observations remain supervised targets. A
reference figure is never a label and archived predicted grades are never reused.

Area1 grid bounds include all collar XY coordinates plus at least 200 m margins,
using coordinates rather than held-out labels. Production interpretation vetoes
Sheet1 nonmineralized intervals and all-depth ore interpretation at known barren
hole columns, while leaving raw predictions and independent metrics untouched.
Mixed positive/negative overlap in the same voxel retains positive evidence and
is audited rather than silently changing the source records. Cross-source grade
versus barren conflicts are recorded, not allowed to invent a production orebody.

After training, separate full-source frozen inference creates `production/`;
`independent/area1/` retains independent raw results/test reports. `maps/`
contains separate production/evaluation maps. `production/production_3d/`
contains multiview probability, threshold surfaces, implicit shape/source
observations, edge-hole sections, predicted-grade and supported-grade views.
Missing grade fields are explicitly skipped rather than filled from history.
`production/drillhole_connectivity_audit.csv` separates domain coverage from
thresholded connectivity. No positive probability is forced just to cover a hole.
`run_status.json` tracks preparing/training/export/inference/complete/failed;
`configuration.json`, `source_fingerprints.json` and `code_snapshot/`
preserve reproducibility. Quantities are not automatically recomputed or increased.

## Connected production inference without retraining

```powershell
python -m ACAWLR.standalone.predict_connected_production --output ACAWLR/figure/area1_connected_production_new
```

Strictly loads the existing Area1 grade checkpoint (including its frozen
probability backbone and exact saved direction prior), rebuilds the original
training thickness quantiles, and predicts from all-source geological features.
Production-only layer affinity uses connected all-source interpretation geometry
with a bounded 200 m XY extension; no vertical dilation or additional observed
negative cells are allowed. FP32 tiled inference preserves checkpoint parameters
and buffers, uses no optimizer, and applies no post-hoc 0.6 multiplier. The output
includes new prediction Excel, geometry, hole comparisons, manifests, and separate
production-interpretation and frozen independent-test figures. No canonical
prediction or held-out metric files are overwritten. Production conditioning uses
previously held-out observations and must not be reported as independent test
performance. The interpretation band is not proof of high model probability or
an economic orebody; resource quantities are not automatically increased.

To render only existing predictions and frozen test metrics:

```powershell
python -m ACAWLR.standalone.render_production_evaluation_maps --output ACAWLR/figure/area1_separate_maps_new
```

## Audit current mineralization

```powershell
python -m ACAWLR.standalone.audit_current_mineralization --output ACAWLR/figure/area1_current_audit
```

Reads current prediction Excel, aligned geological geometry, and the source
workbook. Writes an isolated western-hole comparison, observation/support
accounting, and resource comparisons at identical probability thresholds.
The output directory must not already exist. Model probabilities, labels,
training, and canonical scientific products remain unchanged. Resource-domain
occupancy is reported separately from full-inference-space occupancy. Historical
interpretation snapshots are checked against the current probability field.

This directory contains optional command-line tools and plotting scripts.
They depend on the `ACAWLR` package but are not part of the core training,
data, model, or public API modules.

Run them from the repository root, for example:

```powershell
python ACAWLR/standalone/data_statistics.py
```

Package modules and tests remain in their original locations so imports such
as `from ACAWLR.run_example import ...` stay compatible.

## Refresh classified projection markers

```powershell
python -m ACAWLR.standalone.refresh_projection_markers --figure-root ACAWLR/figure
```

Reads prediction/projection Excel and source Sheet9 classes, preserves original
probabilities and masks, and backs up replaced images/reports. Refreshes existing
Area 1/2 geological projections, depth slices, uranium comparisons, potential
thickness projections and training diagnostic threshold plots without retraining.
Report threshold is explicitly fixed at 0.60 by `REPORT_FROZEN_THRESHOLD`;
sample-optimal thresholds remain diagnostic. Populated geological depths are
selected without lowering the 0.60 slice threshold. Probability maps use a
light-to-orange-red continuous palette. Sample audits distinguish observed
voxels from intervals, holes, and unlabeled inference voxels.
Optional `--borehole-workbook` selects the Sheet1/9 source.

## Restore the archived GemPy voxel comparison

Run from the package parent directory, using a new output directory:

```powershell
python -m ACAWLR.standalone.gempy_voxel_comparison --source-root ACAWLR/figure/current_masks_rebuild_20261120/inputs --out ACAWLR/figure/gempy_restored_new/voxel
```

Reads the explicitly selected probability NPZ, not a newer semantics artifact.
The archived finite `valid_mask` domain and threshold 0.60 reproduce the native
GemPy counts recorded in the reference figures: Area 1 has 15,453 voxels in six
modeled bodies; Area 2 has 3,854 voxels in two modeled bodies. These are historical
prediction reconstructions, not results of the current retrained network.

The left display uses the native 50 x 50 x 5 m grid. The right display uses
150 x 150 x 50 m intersecting blocks of the SAME native GemPy reconstruction;
boundary blocks are trimmed to each modeled body's native bounding box.
Unlike the original comparison, coarse probabilities are not averaged and
GemPy is not fitted again, so thin bodies and their outer extents cannot vanish
solely because of a different probability grid. Local stair steps and subcell
gaps remain resolution dependent; display volumes are not resource estimates.
The command refuses an existing output root. Back up PNG/JSON files before
manually publishing the validated new figures to an existing figure directory.
# Current orebody reporting correction (2026-11-26)

Area2 is temporarily **220.23 t**, using its archived physical-surface scenario,
not the current P>=0.82 full-voxel result of 3340.09 t. Area1 remains
5295.72 t at P>=0.82; its P>=0.60 morphology provides continuity for
source-anchored geodesic attribution. This attribution is interpretive, not
validated geological identity. Conflicts/ties remain unresolved; unanchored
components alone are candidate scattered supplements. No target share is fitted.

```bash
python -m ACAWLR.standalone.correct_orebody_reporting --output ACAWLR/figure/orebody_reporting_corrected_new
```

Use `python -m ACAWLR.standalone.verify_corrected_orebody_reporting --output <new-output> --chapter <original-chapter>`
to independently check source hashes, all voxel/group metal sums and Word tables.
An optional `--document-output <new-document>` publishes only to a previously nonexistent file.

This produces separate Word/Excel/voxel ledgers without modifying the original
chapter, source data, masks or model. The old `allocate_production_orebodies`
100 m / 5 m proximity result is a diagnostic only and is superseded for reporting;
its unassigned fraction must not be called the scattered-orebody fraction.
