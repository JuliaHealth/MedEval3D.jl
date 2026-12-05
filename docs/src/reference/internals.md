# Internals

Docstrings of the modules and of the helpers that the public functions are built on. Names
on this page can change without a deprecation.

## Modules

```@docs
MedEval3D.MainAbstractions
MedEval3D.MainOverlap
MedEval3D.InformationTheorhetic
MedEval3D.VolumeMetric
MedEval3D.ConfusionCounts
MedEval3D.InterClassCorrKernel
MedEval3D.MeansMahalinobis
MedEval3D.Losses
```

## Kernel helpers

```@autodocs
Modules = [MedEval3D.KAUtils]
```

## Helpers of the metric and loss code

```@docs
MedEval3D.MainAbstractions.confusionMetrics
MedEval3D.MainAbstractions.fillConfusionMetrics!
MedEval3D.InformationTheorhetic.entropies
MedEval3D.InformationTheorhetic.plog2
MedEval3D.RandIndex.binomial
MedEval3D.Losses.reducePartials
MedEval3D.Losses.distance_field
MedEval3D.BasicStructs.ImageConstants
```

## Bit operations

Used by the Hausdorff kernel of the CUDA extension. Bit positions start at 1 for the least
significant bit.

```@autodocs
Modules = [MedEval3D.BitWiseUtils]
```
