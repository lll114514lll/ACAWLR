# Sheet1 and Sheet10/11 mask fusion

The post-inference geological mask uses source Sheet1 records with
`mineralized > 0`, alongside GemPy layers built from Sheet10/11. Empty Sheet10/11
records are not evidence of a negative drilling label.

Source Sheet1 interval positions use absolute collar elevation minus recorded
depth. A positive record retains every grid cell with positive overlap with
that recorded interval at its actual hole XY. When mineralized thickness is
smaller than the record interval, its exact within-interval position is unknown;
the raster denotes interval evidence, not invented subinterval geometry.
No Sheet7 score, model probability, prior, or inferred target becomes a positive
observation. Thin intervals are retained and negative records are not promoted.

For propagated local layer thickness, the default source weights are
Sheet10/11 **0.6** and Sheet1 **0.4**. The proposed band thickness is their
weighted average, but never smaller than the GemPy layer. Exact Sheet1 evidence
and GemPy layer anchors are always retained regardless of the weights. Weights
do not scale raw probabilities or change the 0.6/0.7/0.8 display thresholds.
Physical Z buffers and existing same-object bounded XY-gap interpolation remain
in effect. Sheet1-only observations are kept in their own columns without a
full-area XY or Z dilation. Separate observed runs are not replaced by their
bounding interval. Conflicting exact observations in protected layer gaps are
retained and explicitly reported rather than silently deleted.

Source weights are positive keyword arguments to `build_stratiform_geo_mask`:
`sheet10_11_weight` and `sheet1_weight`; they are normalized before fusion.
Source data, retained/rejected intervals, weights, observed-only columns, and
gap conflicts are persisted in the geometry and figure audit artifacts.

All area controls may condition a post-inference interpretation, including
validation/test holes. This is not a change to train-fold targets or model
selection. The resulting geometry is observation-conditioned and is not an
independent test result. Figures named section-result implicit modeling remain
Sheet10/11-only. Uranium statistics remain descriptive Sheet7 comparisons.

`rebuild_current_outputs` reads the explicit `--borehole-workbook` or the default
source drilling workbook, never an inferred voxel target as a substitute. Its
probability fields still come exclusively from the specified exported Excel.
`run_gempy_modeling` uses the same interval rasterizer on its source workbook
frame, so the two generation paths cannot silently omit Sheet1.
