# Choose the metrics to compute

Set the field of each wanted metric to `true` in a `ConfigurtationStruct` and pass it to
`calcMetricGlobal`.

```jldoctest select
julia> using MedEval3D, MedEval3D.BasicStructs, MedEval3D.MainAbstractions

julia> reference = zeros(UInt8, 6, 9, 4); reference[2:4, 3:6, 2:3] .= 1;

julia> prediction = zeros(UInt8, 6, 9, 4); prediction[3:5, 5:8, 2:3] .= 1;

julia> conf = ConfigurtationStruct(dice=true, vol=true, md=true);

julia> prepared = prepareMetrics(conf);

julia> res = calcMetricGlobal(prepared, conf, reference, prediction, 1);

julia> res.dice, res.vol
(0.3333333333333333, 1.0)

julia> round(res.md; digits=4)
2.1679
```

## Fields

| Field of `ConfigurtationStruct` and `ResultMetrics` | Metric |
|---|---|
| `dice` | Dice coefficient |
| `jaccard` | Jaccard coefficient |
| `gce` | global consistency error |
| `vol` | volume similarity |
| `randInd` | adjusted Rand index |
| `ic` | interclass correlation |
| `kc` | Cohen kappa |
| `mi` | mutual information |
| `vi` | variation of information |
| `md` | Mahalanobis distance |

`ConfigurtationStruct` also has the fields `hd` (Hausdorff distance) and `sliceWiseMetrics`
(metrics per slice). `calcMetricGlobal` ignores both, and `res.hd` stays -1.0. The Hausdorff
kernel is written for CUDA.jl only; [`MedEval3D.cudaExtension`](@ref) returns the module
that holds it.

## Tell a computed metric from a skipped one

A metric that was not requested reads -1.0 in the result.

```jldoctest select
julia> res.jaccard, res.kc, res.hd
(-1.0, -1.0, -1.0)
```

-1.0 is also a legal value: two complementary masks have an interclass correlation of -1,
and a Cohen kappa of -1 when each fills half of the volume. So decide from the configuration which fields to read and
do not test the result for -1.0.

## Reuse the prepared dictionary

`prepareMetrics(conf)` is called once. The dictionary it returns serves every later call
with the same `conf`. On the CPU that includes calls on volumes of another size:

```jldoctest select
julia> small = calcMetricGlobal(prepared, conf, reference[:, :, 2:3], prediction[:, :, 2:3], 1);

julia> small.dice
0.3333333333333333
```

On the CPU and on Metal the dictionary stays empty, so the size of the volume does not
matter. With CUDA.jl loaded, the first call on `CuArray` inputs stores the thread and block
counts of the kernel in it; make a new dictionary when the size of the volume changes.
