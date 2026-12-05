"""
Interclass correlation between the gold standard and the segmentation, as defined in
Taha et al. and implemented in EvaluateSegmentation
(https://github.com/Visceral-Project/EvaluateSegmentation):

    m_i   = (g_i + s_i) / 2                       per voxel mean of the two masks
    ssw   = sum((g_i - m_i)^2 + (s_i - m_i)^2) / n
    ssb   = sum((m_i - grandMean)^2) / (n - 1) * 2
    icc   = (ssb - ssw) / (ssb + ssw)

For binary masks every voxel is one of four cases (both set, only one set, none set), so
the sums above are functions of the confusion counts. The device work is the counting
kernel in `ConfusionCounts`; the rest is a few Float64 operations on the host.
"""
module InterClassCorrKernel
using ..ConfusionCounts

export calculateInterclassCorr, interclassCorrFromCounts

"""
    interclassCorrFromCounts(tp, fp, fn, tn)::Float64

Interclass correlation from the confusion counts. Returns `NaN` when both masks are
constant and equal (all voxels set or none set), where the coefficient is undefined.
"""
function interclassCorrFromCounts(tp, fp, fn, tn)::Float64
    tp, fp, fn, tn = Float64(tp), Float64(fp), Float64(fn), Float64(tn)
    n = tp + fp + fn + tn
    grandMean = ((tp + fn) + (tp + fp)) / (2 * n)
    # voxels set in exactly one mask contribute (1 - 0.5)^2 + (0 - 0.5)^2 = 0.5 each
    ssw = 0.5 * (fp + fn)
    ssb = tp * (1 - grandMean)^2 + (fp + fn) * (0.5 - grandMean)^2 + tn * grandMean^2
    ssw = ssw / n
    ssb = ssb / (n - 1) * 2
    return (ssb - ssw) / (ssb + ssw)
end

"""
    calculateInterclassCorr(gold, segm, numberToLookFor)::Float64

Interclass correlation of the voxels equal to `numberToLookFor` in `gold` and `segm`.
Runs on whatever KernelAbstractions backend the two arrays live on.
"""
function calculateInterclassCorr(gold, segm, numberToLookFor)::Float64
    counts = confusionCounts(gold, segm, numberToLookFor)
    return interclassCorrFromCounts(counts.tp, counts.fp, counts.fn, counts.tn)
end

end#InterClassCorrKernel
