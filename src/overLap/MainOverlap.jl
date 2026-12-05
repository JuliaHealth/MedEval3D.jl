
"""
calculates main overlap metrics
based on https://github.com/Visceral-Project/EvaluateSegmentation/blob/master/source/DiceCoefficientMetric.h
https://github.com/Visceral-Project/EvaluateSegmentation/blob/master/source/JaccardCoefficientMetric.h
https://github.com/Visceral-Project/EvaluateSegmentation/blob/master/source/GlobalConsistencyError.h
"""
module MainOverlap
using ..BasicStructs, Parameters

export calculateBAsicOverlap, dice, jaccard, gce

"""
    calculateBAsicOverlap(TnTpFpFns::Vector{Float64}, res::ResultMetrics)::ResultMetrics

A copy of `res` with the Dice coefficient, the Jaccard coefficient and the global consistency
error filled in from the counts `TnTpFpFns`, given in the order `[tn, tp, fp, fn]`.
"""
function calculateBAsicOverlap(TnTpFpFns::Vector{Float64} , res::ResultMetrics) ::ResultMetrics
    tn = TnTpFpFns[1]
    tp = TnTpFpFns[2]
    fp = TnTpFpFns[3]
    fn = TnTpFpFns[4]

    return reconstruct(res; dice=dice(tp, fp, fn), jaccard=jaccard(tp, fp, fn), gce=gce(tn, tp, fp, fn))

end #calculateDice

"""
    dice(tp, fp, fn)::Float64

Dice coefficient `2tp / (2tp + fp + fn)` from the counts of true positives, false positives
and false negatives. `NaN` when all three are 0 (both masks empty).
"""
function dice(tp,fp, fn)::Float64 
 return  2*tp/(2*tp + fp + fn)
end#dice


"""
    jaccard(tp, fp, fn)::Float64

Jaccard coefficient `tp / (tp + fp + fn)` from the counts of true positives, false positives
and false negatives. `NaN` when all three are 0 (both masks empty).
"""
function jaccard(tp,fp, fn)::Float64 
 return  tp/(tp + fp + fn)
end#jaccard


"""
    gce(tn, tp, fp, fn)::Float64

Global consistency error from the four confusion counts, as in Taha and Hanbury (2015) and
EvaluateSegmentation's `GlobalConsistencyError.h`:

    e1  = (fn * (fn + 2tp) / (tp + fn) + fp * (fp + 2tn) / (tn + fp)) / n
    e2  = (fp * (fp + 2tp) / (tp + fp) + fn * (fn + 2tn) / (tn + fn)) / n
    gce = min(e1, e2)

with `n = tn + tp + fp + fn`. `NaN` when one of the four denominators is 0, which happens
when the gold standard or the segmentation is empty or fills the whole volume.
"""
function gce(tn,tp,fp, fn)::Float64 
    n = tn+fp+fn+tp;
    e1 = ( fn*(fn+ 2*tp)/(tp+fn) + fp*(fp + 2*tn)/(tn+fp) )/n;
    e2 = ( fp*(fp+2*tp)/(tp+fp) + fn*(fn + 2*tn)/(tn+fn) )/n;
    return min(e1, e2);
end#dice


end #MainOverlap