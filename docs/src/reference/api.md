# Public API

The package is organised in submodules. `using MedEval3D` exports no names; load the
submodules you call:

```julia
using MedEval3D
using MedEval3D.BasicStructs        # ConfigurtationStruct, ResultMetrics
using MedEval3D.MainAbstractions    # prepareMetrics, calcMetricGlobal
using MedEval3D.ConfusionCounts     # confusionCounts
using MedEval3D.Losses              # dice_loss, jaccard_loss, cross_entropy_loss, hausdorffdt_loss
```

Several names carry spelling slips from the original code: `ConfigurtationStruct`,
`calculateBAsicOverlap`, `calculateMalahlinobisDistance`, `calculateCohenCappa`,
`getVolumMetric`, and the modules `InformationTheorhetic`, `MeansMahalinobis` and
`Housdorff`. Type them as shown.

## Entry point

```@docs
MedEval3D.BasicStructs.ConfigurtationStruct
MedEval3D.BasicStructs.ResultMetrics
MedEval3D.MainAbstractions.prepareMetrics
MedEval3D.MainAbstractions.calcMetricGlobal
```

## Confusion counts

```@docs
MedEval3D.ConfusionCounts.confusionCounts
```

## Metrics computed from two arrays

`calcMetricGlobal` calls the first two for the fields `ic` and `md`. `maskMoments` returns
the moments of one mask from which the Mahalanobis distance is computed.

```@docs
MedEval3D.InterClassCorrKernel.calculateInterclassCorr
MedEval3D.MeansMahalinobis.calculateMalahlinobisDistance
MedEval3D.MeansMahalinobis.maskMoments
```

## Metrics computed from the counts

Each function takes the counts as numbers of any real type and computes in `Float64`. Note
the argument order: the functions with four arguments take `tn` first, except
`interclassCorrFromCounts`.

| Field of `ResultMetrics` | Function |
|---|---|
| `dice` | `MedEval3D.MainOverlap.dice(tp, fp, fn)` |
| `jaccard` | `MedEval3D.MainOverlap.jaccard(tp, fp, fn)` |
| `gce` | `MedEval3D.MainOverlap.gce(tn, tp, fp, fn)` |
| `vol` | `MedEval3D.VolumeMetric.getVolumMetric(tp, fp, fn)` |
| `randInd` | `MedEval3D.RandIndex.calculateAdjustedRandIndex(tn, tp, fp, fn)` |
| `kc` | `MedEval3D.ProbabilisticMetrics.calculateCohenCappa(tn, tp, fp, fn)` |
| `mi` | `MedEval3D.InformationTheorhetic.mutualInformationMetr(tn, tp, fp, fn)` |
| `vi` | `MedEval3D.InformationTheorhetic.variationOfInformation(tn, tp, fp, fn)` |
| `ic` | `MedEval3D.InterClassCorrKernel.interclassCorrFromCounts(tp, fp, fn, tn)` |

`calculateBAsicOverlap` and `calculateVolumeMetric` take the counts and a `ResultMetrics`
and return a copy with the fields of their metrics filled in.

```@docs
MedEval3D.MainOverlap.dice
MedEval3D.MainOverlap.jaccard
MedEval3D.MainOverlap.gce
MedEval3D.VolumeMetric.getVolumMetric
MedEval3D.RandIndex.calculateAdjustedRandIndex
MedEval3D.ProbabilisticMetrics.calculateCohenCappa
MedEval3D.InformationTheorhetic.mutualInformationMetr
MedEval3D.InformationTheorhetic.variationOfInformation
MedEval3D.InterClassCorrKernel.interclassCorrFromCounts
MedEval3D.MainOverlap.calculateBAsicOverlap
MedEval3D.VolumeMetric.calculateVolumeMetric
```

## Losses

```@docs
MedEval3D.Losses.dice_loss
MedEval3D.Losses.jaccard_loss
MedEval3D.Losses.cross_entropy_loss
MedEval3D.Losses.hausdorffdt_loss
MedEval3D.Losses.distance_transform_edt
```

## CUDA extension

```@docs
MedEval3D.cudaExtension
```
