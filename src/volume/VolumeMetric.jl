
"""
based on  https://github.com/Visceral-Project/EvaluateSegmentation/blob/master/source/VolumeSimilarityCoefficient.h

"""
module VolumeMetric
using ..BasicStructs, Parameters


"""
    calculateVolumeMetric(TnTpFpFns::Vector{Float64}, res::ResultMetrics)::ResultMetrics

A copy of `res` with the volume similarity filled in from the counts `TnTpFpFns`, given in
the order `[tn, tp, fp, fn]`.
"""
function calculateVolumeMetric(TnTpFpFns::Vector{Float64} , res::ResultMetrics) ::ResultMetrics
    tn = TnTpFpFns[1]
    tp = TnTpFpFns[2]
    fp = TnTpFpFns[3]
    fn = TnTpFpFns[4]
return reconstruct(res; vol=getVolumMetric(tp, fp, fn))

end #calculateVolumeMetric


"""
    getVolumMetric(tp, fp, fn)

Volume similarity `1 - abs(fn - fp) / (2tp + fn + fp)` from the counts of true positives,
false positives and false negatives. `NaN` when all three are 0 (both masks empty).
"""
function getVolumMetric(tp,fp, fn )
    # Float64 before the subtraction: with unsigned counts fn - fp wraps whenever fp > fn
    tp, fp, fn = Float64(tp), Float64(fp), Float64(fn)
    return 1- abs(fn-fp)/(2*tp + fn + fp) 
end#getVolumMetric


end#VolumeMetric