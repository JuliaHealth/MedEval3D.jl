"""
Backend-agnostic counting of true positives, false positives and false negatives.
The confusion-matrix metrics (Dice, Jaccard, GCE, Rand index, Cohen kappa, volume
similarity, mutual information, variation of information) and the interclass
correlation are all functions of these counts.
"""
module ConfusionCounts
using KernelAbstractions
using ..KAUtils

export confusionCounts

@kernel function confusionPartialsKernel!(partials, @Const(gold), @Const(segm), goldLabel, segmLabel, chunk, total)
    g = @index(Global, Linear)
    first = (g - 1) * chunk + 1
    last = min(g * chunk, total)
    tp = UInt32(0)
    fp = UInt32(0)
    fn = UInt32(0)
    @inbounds for i in first:last
        boolGold = gold[i] == goldLabel
        boolSegm = segm[i] == segmLabel
        tp += UInt32(boolGold & boolSegm)
        fp += UInt32(!boolGold & boolSegm)
        fn += UInt32(boolGold & !boolSegm)
    end
    @inbounds partials[1, g] = tp
    @inbounds partials[2, g] = fp
    @inbounds partials[3, g] = fn
end

"""
    confusionCounts(gold, segm, numberToLookFor; chunk=DEFAULT_CHUNK)

Counts voxels equal to `numberToLookFor` in the gold standard `gold` and in the algorithm
output `segm`. Returns `(tp, fp, fn, tn)` as `Int64`. Both arrays need the same size and
the same backend (`Array`, `CuArray`, `MtlArray`, ...).
"""
function confusionCounts(gold::AbstractArray, segm::AbstractArray, numberToLookFor; chunk::Integer=DEFAULT_CHUNK)
    size(gold) == size(segm) || throw(DimensionMismatch(
        "gold standard has size $(size(gold)) and segmentation has size $(size(segm))"))
    gold, segm = denseArray(gold), denseArray(segm)
    backend = commonBackend(gold, segm)
    total = length(gold)
    chunk, ngroups = chunkLayout(total, min(chunk, typemax(UInt32)))
    partials = KernelAbstractions.zeros(backend, UInt32, 3, ngroups)
    confusionPartialsKernel!(backend)(partials, gold, segm,
        matchLabel(gold, numberToLookFor), matchLabel(segm, numberToLookFor), chunk, total;
        ndrange=ngroups)
    KernelAbstractions.synchronize(backend)
    sums = sum(Int64, Array(partials); dims=2)
    tp, fp, fn = sums[1], sums[2], sums[3]
    return (tp=tp, fp=fp, fn=fn, tn=total - (tp + fp + fn))
end

end#ConfusionCounts
