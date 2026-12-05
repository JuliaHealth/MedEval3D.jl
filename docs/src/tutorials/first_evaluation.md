# Score a segmentation

This tutorial builds a reference mask and a predicted mask, scores the prediction with one
metric, then with ten, and shows how the numbers move as the prediction gets worse. It runs
on the CPU and takes a few seconds. You need Julia 1.10 or later and the package installed
(`Pkg.add("MedEval3D")`).

## 1. Build two masks

A mask is an array in which the voxels of the structure hold one value, the label. Here
the label is 1 and the background is 0. The reference is a ball of radius 10 voxels in a
64 x 64 x 32 volume. The prediction is the same ball moved 3 voxels along the first axis.

```@example tutorial
ball(center, radius) = UInt8[sum(abs2, (x, y, z) .- center) <= radius^2
                             for x in 1:64, y in 1:64, z in 1:32]

reference = ball((32, 32, 16), 10)
prediction = ball((35, 32, 16), 10)
size(reference), count(==(1), reference), count(==(1), prediction)
```

Both masks have 4169 voxels.

## 2. Compute the Dice coefficient

Three names are needed: the configuration struct, the function that prepares a run and the
function that computes the metrics.

```@example tutorial
using MedEval3D, MedEval3D.BasicStructs, MedEval3D.MainAbstractions

conf = ConfigurtationStruct(dice=true)
prepared = prepareMetrics(conf)
res = calcMetricGlobal(prepared, conf, reference, prediction, 1)
res.dice
```

`ConfigurtationStruct` (the name is spelled this way in the package) marks the metrics to
compute. `prepareMetrics` returns a dictionary that `calcMetricGlobal` takes as its first
argument. The CUDA extension caches its thread and block counts in it; on the CPU and on
Metal it stays empty.
The last argument is the label.

## 3. Check the number by hand

Every overlap metric is a function of four counts: voxels set in both masks (true
positives), only in the prediction (false positives), only in the reference (false
negatives) and in neither (true negatives). `confusionCounts` returns them.

```@example tutorial
using MedEval3D.ConfusionCounts

counts = confusionCounts(reference, prediction, 1)
```

```@example tutorial
2 * counts.tp / (2 * counts.tp + counts.fp + counts.fn)
```

The result equals `res.dice`.

## 4. Ask for every metric

Set more fields of the configuration to `true`. Eight metrics are computed from the
confusion counts and share one counting pass: Dice (`dice`), Jaccard (`jaccard`), global
consistency error (`gce`), volume similarity (`vol`), adjusted Rand index (`randInd`),
Cohen kappa (`kc`), mutual information (`mi`) and variation of information (`vi`). The
other two are the interclass correlation (`ic`) and the Mahalanobis distance (`md`).

```@example tutorial
everything = ConfigurtationStruct(dice=true, jaccard=true, gce=true, vol=true, randInd=true,
    ic=true, kc=true, mi=true, vi=true, md=true)
prepared = prepareMetrics(everything)
res = calcMetricGlobal(prepared, everything, reference, prediction, 1)

for field in fieldnames(ResultMetrics)
    println(rpad(field, 8), round(getfield(res, field); digits=4))
end
```

`hd` is the Hausdorff distance, which `calcMetricGlobal` does not compute, so it keeps its
initial value of -1.0. A metric that was not requested reads -1.0 too. The volume similarity `vol` is 1.0 although the masks differ: it compares the two
volumes, which are equal, and ignores where the voxels are.
[What each metric measures](../explanation/metrics.md) describes all ten.

## 5. Make the prediction worse

Move the ball further away and score each position.

```@example tutorial
println("shift  dice   vol    md     kc")
for shift in (0, 1, 3, 6, 12, 20, 22)
    moved = ball((32 + shift, 32, 16), 10)
    r = calcMetricGlobal(prepared, everything, reference, moved, 1)
    println(lpad(shift, 5), "  ", rpad(round(r.dice; digits=3), 7), rpad(round(r.vol; digits=3), 7),
        rpad(round(r.md; digits=3), 7), round(r.kc; digits=3))
end
```

At a shift of 20 the two balls share one voxel and the Dice coefficient is 1/4169, which
prints as 0.0. At 22 they share none and it is exactly 0, as it is for every larger shift.
The Mahalanobis distance `md` keeps growing with the shift, so it separates a near miss
from a far one. The Cohen kappa `kc` follows the Dice coefficient and ends slightly below
0. The volume similarity is 1.0 in every row.

The dictionary from step 4 served all seven calls. Call `prepareMetrics` once per
configuration and reuse the dictionary for every image.

## Next

- [Choose the metrics to compute](../howto/select_metrics.md)
- [Score every label of a multi-class mask](../howto/multiple_labels.md)
- [Handle empty masks](../howto/empty_masks.md)
