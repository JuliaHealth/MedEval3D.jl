# Score a probability map

The metrics compare voxels with the label by equality. They apply no threshold, so a
network output of 0.9 does not count as the label 1.

```jldoctest prob
julia> using MedEval3D.ConfusionCounts

julia> reference = ones(Float32, 3, 4, 5);

julia> probabilities = fill(0.9f0, 3, 4, 5);

julia> confusionCounts(reference, probabilities, 1)
(tp = 0, fp = 0, fn = 60, tn = 0)
```

Threshold the map first and score the resulting mask.

```jldoctest prob
julia> mask = probabilities .> 0.5f0;

julia> confusionCounts(reference .== 1, mask, true)
(tp = 60, fp = 0, fn = 0, tn = 0)
```

On the CPU `probabilities .> 0.5f0` is a `BitArray`. On a GPU the same broadcast returns a
device array of `Bool`, which is scored the same way (checked with `MtlArray` on Metal).

For a multi-class output, take the arg-max over the class dimension to get an integer
label map and follow
[Score every label of a multi-class mask](multiple_labels.md).

To compare a probability map with a target without a threshold, use the functions in
[Use the loss functions](losses.md).
