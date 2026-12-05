# Score masks that carry spatial metadata

MedEval3D takes plain arrays. No function takes or checks voxel spacing, origin or
direction. Of the geometry, only the array size is checked. Two masks of the same
size on different grids are compared voxel by voxel without a warning, so check the grids
before the call.

## Check the two grids

Image containers such as `MedImage` from MedImages.jl keep the voxels in one field
(`voxel_data`) and the geometry in others (`spacing`, `origin`, `direction`). The example
uses named tuples with the same field names.

```@example spatial
using MedEval3D, MedEval3D.BasicStructs, MedEval3D.MainAbstractions

identity9 = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

voxels = zeros(UInt8, 16, 16, 8); voxels[5:10, 5:10, 3:6] .= 1
reference = (voxel_data=voxels, spacing=(0.8, 0.8, 2.5), origin=(-100.0, -80.0, 12.5), direction=identity9)

voxels = zeros(UInt8, 16, 16, 8); voxels[6:11, 5:10, 3:6] .= 1
prediction = (voxel_data=voxels, spacing=(0.8, 0.8, 2.5), origin=(-100.0, -80.0, 12.5), direction=identity9)

function sameGrid(a, b; atol=1e-6)
    size(a.voxel_data) == size(b.voxel_data) &&
        all(isapprox.(a.spacing, b.spacing; atol=atol)) &&
        all(isapprox.(a.origin, b.origin; atol=atol)) &&
        all(isapprox.(a.direction, b.direction; atol=atol))
end

sameGrid(reference, prediction)
```

Score the voxel arrays only when the grids agree.

```@example spatial
conf = ConfigurtationStruct(dice=true, md=true)
sameGrid(reference, prediction) || error("resample the prediction to the grid of the reference first")
res = calcMetricGlobal(prepareMetrics(conf), conf, reference.voxel_data, prediction.voxel_data, 1)
round(res.dice; digits=4), round(res.md; digits=4)
```

When the grids differ, resample the prediction to the grid of the reference with the
library that loaded the images (MedImages.jl has `resample_to_image` for this) and score
the result. Nearest-neighbour interpolation keeps the labels intact.

## Which results depend on the spacing

None of the ten metrics changes with the spacing, as long as both masks are on one grid:

- the overlap, pair-counting and information metrics are functions of voxel counts, and
  every voxel of a grid has the same volume;
- the Mahalanobis distance is computed from voxel indices, and it does not change under an
  invertible affine map of the coordinates, so the index value equals the value in
  millimetres for any spacing, direction and origin.

A physical volume has to be computed from a count and the spacing. `confusionCounts` gives
the counts:

```@example spatial
using MedEval3D.ConfusionCounts

counts = confusionCounts(reference.voxel_data, prediction.voxel_data, 1)
voxelVolume = prod(reference.spacing)                      # mm^3
(referenceVolume=(counts.tp + counts.fn) * voxelVolume, predictionVolume=(counts.tp + counts.fp) * voxelVolume)
```

The distance transform behind `hausdorffdt_loss` works in voxel units and is not scaled by
the spacing.
