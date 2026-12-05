# Score every label of a multi-class mask

`calcMetricGlobal` scores one label per call. The label is its fifth argument,
`numberToLookFor`: the voxels equal to it form the mask and every other voxel is background. For a mask with several labels, call it once
per label.

```@example labels
using MedEval3D, MedEval3D.BasicStructs, MedEval3D.MainAbstractions

# 0 = background, 1 = liver, 2 = tumour
reference = zeros(UInt8, 8, 8, 4)
reference[2:6, 2:6, 1:3] .= 1
reference[3:4, 3:4, 2] .= 2

prediction = zeros(UInt8, 8, 8, 4)
prediction[2:6, 3:7, 1:3] .= 1
prediction[3:4, 4:5, 2] .= 2

conf = ConfigurtationStruct(dice=true, jaccard=true)
prepared = prepareMetrics(conf)
labels = Dict(1 => "liver", 2 => "tumour")

for (label, name) in sort(collect(labels))
    res = calcMetricGlobal(prepared, conf, reference, prediction, label)
    println(rpad(name, 8), "dice ", round(res.dice; digits=3), "  jaccard ", round(res.jaccard; digits=3))
end
```

The label is converted to the element type of each array before the comparison. A label
the element type cannot hold is an error:

```jldoctest
julia> using MedEval3D.ConfusionCounts

julia> confusionCounts(zeros(UInt8, 2, 2, 2), zeros(UInt8, 2, 2, 2), 300)
ERROR: InexactError: trunc(UInt8, 300)
[...]
```

## Merge labels before scoring

To score the union of several labels (liver and tumour as one organ), build the binary
mask yourself and score the value `true`.

```@example labels
organReference = reference .> 0
organPrediction = prediction .> 0
res = calcMetricGlobal(prepared, conf, organReference, organPrediction, true)
round(res.dice; digits=3)
```
