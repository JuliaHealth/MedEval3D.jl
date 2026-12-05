# MedEval3D.jl

MedEval3D.jl scores a 3D segmentation mask against a reference mask. It computes ten
metrics from the paper of Taha and Hanbury[^taha] and four segmentation losses. The same call
runs on the CPU (`Array`), on Apple Silicon GPUs (`MtlArray`) and on NVIDIA GPUs
(`CuArray`). The kernels are written with
[KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl); for `CuArray`
inputs eight of the metrics use a kernel written for CUDA.jl.

## Install

```julia
using Pkg
Pkg.add("MedEval3D")
```

The package needs Julia 1.10 or later. CUDA.jl and Metal.jl are not installed with it; add
the one that matches your GPU when you need it.

## A first call

Two 3 x 3 x 3 masks: the reference is all ones and the prediction misses four voxels.

```jldoctest
julia> using MedEval3D, MedEval3D.BasicStructs, MedEval3D.MainAbstractions

julia> reference = ones(UInt8, 3, 3, 3);

julia> prediction = ones(UInt8, 3, 3, 3);

julia> prediction[1, 1, 1] = prediction[3, 3, 3] = prediction[3, 2, 3] = prediction[3, 2, 2] = 0;

julia> conf = ConfigurtationStruct(dice=true, jaccard=true);

julia> res = calcMetricGlobal(prepareMetrics(conf), conf, reference, prediction, 1);

julia> res.dice
0.92

julia> res.jaccard
0.8518518518518519
```

`ConfigurtationStruct` is spelled this way in the package. The last argument of
`calcMetricGlobal`, here 1, is the label that marks the structure in both arrays.

23 voxels are set in both masks and 4 only in the reference, so the Dice coefficient is
`2 * 23 / (2 * 23 + 4) = 0.92` and the Jaccard coefficient is `23 / 27`.

## Where to go next

| You want to | Read |
|---|---|
| learn the package step by step | [Score a segmentation](tutorials/first_evaluation.md) |
| solve one task | the how-to guides, starting with [Choose the metrics to compute](howto/select_metrics.md) |
| look up a function | [Public API](reference/api.md) |
| know what a number means | [What each metric measures](explanation/metrics.md) |

## Metrics and backends

| | CPU | CUDA | Metal |
|---|---|---|---|
| Dice, Jaccard, global consistency error, volume similarity, adjusted Rand index, Cohen kappa, mutual information, variation of information | yes | yes | yes |
| Interclass correlation | yes | not yet run | yes |
| Mahalanobis distance | yes | not yet run | yes |
| `dice_loss`, `jaccard_loss`, `cross_entropy_loss`, `hausdorffdt_loss` | yes | not yet run | yes |
| Hausdorff distance (a CUDA.jl kernel that `calcMetricGlobal` does not call, not one of the ten) | no | yes | no |

CI runs the tests of the CPU column on Linux and macOS. The same tests run on Metal when
the suite is started on an Apple Silicon Mac. CI has no NVIDIA GPU, so it does not test the
CUDA column. "Not yet run" marks the rows where a `CuArray` would go through the
KernelAbstractions kernels, a combination that has not been run on an NVIDIA GPU.

[^taha]: Taha, A.A., Hanbury, A. Metrics for evaluating 3D medical image segmentation: analysis, selection, and tool. BMC Medical Imaging 15, 29 (2015). [doi:10.1186/s12880-015-0068-x](https://doi.org/10.1186/s12880-015-0068-x)
