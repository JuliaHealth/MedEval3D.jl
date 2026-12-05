
module ProbabilisticMetrics
using ..BasicStructs, Parameters
 export calculateCohenCappa

# """
# calculate  probabilistic metrics - Intercalss Correlation and Cohen cappa  based on precalulated constants
# G,T - ground truth and evaluated masks - 3 dimensional arrays of supplied type-  maskNumb
# isVariedSlice - true if slices are of variable thickness
# TnTpFpFns - list of basic metrics - in the order [tn,tp,fp,fn ] 
# res - ResultMetrics struct holding result of all metrics calculated for given run
# return modified ResultMetrics with added  Intercalss Correlation and Cohen cappa
# """
# calculateProbabilisticMetricStr
# function calculateProbabilisticMetric(::Type{maskNumb} 
#     ,G::Array{maskNumb, 3}
#     ,T::Array{maskNumb, 3}
#     ,TnTpFpFns::Vector{Float64} 
#     ,isVariedSlice::Bool
#     ,res::ResultMetrics) ::ResultMetrics


# return setproperties(res, ( Kc=calculateCohenCappa(TnTpFpFns), )  ) 

# end #calculateProbabilisticMetric


# """
# calculate  Interclass correlaion
# G,T - ground truth and evaluated masks - 3 dimensional arrays of supplied type-  maskNumb
# res - ResultMetrics struct holding result of all metrics calculated for given run
# return Interclass correlaion between G and T
# """
# calculateInterClassCorrStr
# function calculateInterClassCorr(::Type{maskNumb} 
#     ,G::Array{maskNumb, 3}
#     ,T::Array{maskNumb, 3}
#     ,numberElements::Bool) ::Float64

#      mean_f = voxelprocesser->mean_f 
#      mean_m = voxelprocesser->mean_m 
#      ssw = 0 
#      ssb = 0 
#      grandmean = (mean_f + mean_m)/2 
#     for (int i = 0  i < numberElements  i++)
#     {
#          val_f = values_f[i] 
#          val_m = values_m[i] 
#          m = (val_f + val_m)/2 
#         ssw += pow(val_f - m, 2) 
#         ssw += pow(val_m - m, 2) 
#         ssb += pow(m - grandmean, 2) 
#     }
#     ssw = ssw/numberElements 
#     ssb = ssb/(numberElements-1) * 2 
#      icc = (ssb - ssw)/(ssb + ssw) 
#     return icc 

# end #calculateInterClassCorr



"""
    calculateCohenCappa(tn, tp, fp, fn)::Float64

Cohen kappa `(agreement - chance) / (n - chance)` from the four confusion counts, with
`agreement = tp + tn`, `chance = ((tn + fn) * (tn + fp) + (fp + tp) * (fn + tp)) / n` and
`n = tn + tp + fp + fn` (Taha and Hanbury 2015). `NaN` when both masks are empty or both
fill the whole volume.
"""
function calculateCohenCappa(tn,tp,fp, fn ) ::Float64
    # Float64 before any product: the CUDA kernel hands over UInt32 counts, and the products wrap
    tn, tp, fp, fn = Float64(tn), Float64(tp), Float64(fp), Float64(fn)
    agreement = tp + tn 
    chance_0 = (tn+fn)*(tn+fp) 
    chance_1 = (fp+tp)*(fn+tp) 
    sum = (tn + fn + fp + tp) 
    chance = (chance_0 + chance_1)/sum 
    return (agreement - chance)/(sum - chance) 
end #calculateVolumeMetric







end#ProbabilisticMetrics
