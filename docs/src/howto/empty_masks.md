# Handle empty masks

A case in which the structure is absent from the reference, from the prediction or from
both makes several formulas divide 0 by 0. `calcMetricGlobal` then returns `NaN` for those
metrics and does not throw. The table lists the value of each field.

| Field | both masks empty | prediction empty, reference not | reference empty, prediction not |
|---|---|---|---|
| `dice`, `jaccard` | `NaN` | 0 | 0 |
| `vol` | `NaN` | 0 | 0 |
| `gce` | `NaN` | `NaN` | `NaN` |
| `randInd` | 0 | 0 | 0 |
| `kc` | `NaN` | 0 | 0 |
| `ic` | `NaN` | between -1 and 0 | between -1 and 0 |
| `mi` | 0 | 0 | 0 |
| `vi` | 0 | entropy of the reference mask | entropy of the prediction mask |
| `md` | `NaN` | `NaN` | `NaN` |

The global consistency error, the Cohen kappa and the interclass correlation are also
`NaN` when both masks fill the whole volume, and the global consistency error is `NaN`
when one of them does. With one empty mask and `a` voxels in the other, in a volume of `n`
voxels, the interclass correlation is `(1 - a) / (2n - a - 1)`: 0 for a single voxel and
-0.0565 for a mask of 24 voxels in a volume of 216. The adjusted Rand index of two empty
masks is 0 divided by 0 as well; the package returns 0 for it.

## Find the empty cases

`confusionCounts` tells which masks are empty before any metric is computed:
`tp + fn` is the size of the reference mask and `tp + fp` the size of the prediction mask.

```@example empty
using MedEval3D, MedEval3D.BasicStructs, MedEval3D.MainAbstractions
using MedEval3D.ConfusionCounts

box = zeros(UInt8, 6, 9, 4); box[2:4, 3:6, 2:3] .= 1
shifted = zeros(UInt8, 6, 9, 4); shifted[3:5, 5:8, 2:3] .= 1
nothingThere = zeros(UInt8, 6, 9, 4)

cases = ["case A" => (box, shifted), "case B" => (box, nothingThere), "case C" => (nothingThere, nothingThere)]

for (name, (reference, prediction)) in cases
    counts = confusionCounts(reference, prediction, 1)
    println(name, ": reference ", counts.tp + counts.fn, " voxels, prediction ", counts.tp + counts.fp, " voxels")
end
```

## Average over a dataset

Decide what an empty case is worth and apply the rule yourself. In the example a case with
two empty masks has no Dice coefficient: it is left out of the mean and counted separately.
A case with one empty mask scores 0 and stays in.

```@example empty
conf = ConfigurtationStruct(dice=true)
prepared = prepareMetrics(conf)

scores = Float64[]
bothEmpty = 0
for (name, (reference, prediction)) in cases
    res = calcMetricGlobal(prepared, conf, reference, prediction, 1)
    if isnan(res.dice)
        global bothEmpty += 1
    else
        push!(scores, res.dice)
    end
end

(meanDice=sum(scores) / length(scores), scored=length(scores), bothEmpty=bothEmpty)
```

The mean of a vector that contains one `NaN` is `NaN`, which is why the loop filters first.
