"""
making it possible to invoke metrics in simple way
"""
module MainAbstractions
using KernelAbstractions
using ..BasicStructs
using ..MainOverlap, ..RandIndex, ..ProbabilisticMetrics, ..VolumeMetric, ..InformationTheorhetic
using ..KAUtils, ..ConfusionCounts, ..InterClassCorrKernel, ..MeansMahalinobis
export prepareMetrics, calcMetricGlobal

"""
    prepareMetrics(confStruct::ConfigurtationStruct)

The dictionary `calcMetricGlobal` takes as its first argument. Create it once and pass it to
every call that uses the same `confStruct`.

The KernelAbstractions kernels need no preparation, so the dictionary starts empty. A backend
that has a launch configuration worth caching (the CUDA extension caches the thread and block
numbers from the occupancy API) stores it in the dictionary on the first `calcMetricGlobal` call.
"""
function prepareMetrics(confStruct::ConfigurtationStruct)
    return Dict{Any,Any}()
end

isAnyConfusionMatrixMetric(confStruct) = (confStruct.dice || confStruct.jaccard || confStruct.gce || confStruct.vol || confStruct.randInd || confStruct.kc || confStruct.mi || confStruct.vi)

"""
loading the metrics marked in conf into metricsTuplGlobal, entries
   4) dice
   5) jaccard
   6) gce
   7) randInd
   8) cohen kappa
   9) volume metric
   10) mutual information
   11) variation of information
"""
function fillConfusionMetrics!(metricsTuplGlobal, tp, fp, fn, tn, conf)
    if (conf.dice) metricsTuplGlobal[4] = MainOverlap.dice(tp, fp, fn) end
    if (conf.jaccard) metricsTuplGlobal[5] = MainOverlap.jaccard(tp, fp, fn) end
    if (conf.gce) metricsTuplGlobal[6] = MainOverlap.gce(tn, tp, fp, fn) end
    if (conf.randInd) metricsTuplGlobal[7] = RandIndex.calculateAdjustedRandIndex(tn, tp, fp, fn) end
    if (conf.kc) metricsTuplGlobal[8] = ProbabilisticMetrics.calculateCohenCappa(tn, tp, fp, fn) end
    if (conf.vol) metricsTuplGlobal[9] = VolumeMetric.getVolumMetric(tp, fp, fn) end
    if (conf.mi) metricsTuplGlobal[10] = InformationTheorhetic.mutualInformationMetr(tn, tp, fp, fn) end
    if (conf.vi) metricsTuplGlobal[11] = InformationTheorhetic.variationOfInformation(tn, tp, fp, fn) end
    return metricsTuplGlobal
end

"""
    confusionMetrics(backend, preparedDict, confStruct, gold, segm, numberToLookFor)

Vector of 11 Float64 with the confusion-matrix metrics marked in `confStruct` (layout as in
`fillConfusionMetrics!`). This method counts with the KernelAbstractions kernel and works on
every backend; a package extension can add a method for its own backend type.
"""
function confusionMetrics(backend, preparedDict, confStruct, gold, segm, numberToLookFor)
    counts = confusionCounts(gold, segm, numberToLookFor)
    # Float64 so the products in the Rand index and the consistency error can not overflow
    return fillConfusionMetrics!(zeros(Float64, 11), Float64(counts.tp), Float64(counts.fp),
        Float64(counts.fn), Float64(counts.tn), confStruct)
end

"""
    calcMetricGlobal(preparedDict, confStruct, goldGPU, segmGPU, numberToLookFor)::ResultMetrics

Computes the metrics marked in `confStruct` for one label and returns them in a
`ResultMetrics`.

- `preparedDict`: the dictionary from `prepareMetrics(confStruct)`
- `confStruct`: a `ConfigurtationStruct` with the wanted metrics set to `true`
- `goldGPU`, `segmGPU`: the gold standard and the output of the algorithm, two arrays of the
  same size on the same KernelAbstractions backend (`Array`, `CuArray`, `MtlArray` ...). The
  Mahalanobis distance (`md`) needs 3 dimensional arrays.
- `numberToLookFor`: the label of interest. A voxel belongs to a mask when it equals this
  value; the value is converted to the element type of each array.

The arrays are compared voxel by voxel. The function takes no voxel spacing, origin or
direction, so both arrays have to be on the same grid already.
"""
function calcMetricGlobal(preparedDict, confStruct, goldGPU, segmGPU, numberToLookFor)::ResultMetrics
    res = ResultMetrics()
    # a CPU mask such as `arr .> 0` is a BitArray, which has no KernelAbstractions backend
    goldGPU, segmGPU = denseArray(goldGPU), denseArray(segmGPU)
    backend = commonBackend(goldGPU, segmGPU)

    if (isAnyConfusionMatrixMetric(confStruct))
        metricsTuplGlobal = confusionMetrics(backend, preparedDict, confStruct, goldGPU, segmGPU, numberToLookFor)
        # only the requested entries were filled in; the others stay at -1.0 in `res`
        if (confStruct.dice) res.dice = metricsTuplGlobal[4] end
        if (confStruct.jaccard) res.jaccard = metricsTuplGlobal[5] end
        if (confStruct.gce) res.gce = metricsTuplGlobal[6] end
        if (confStruct.randInd) res.randInd = metricsTuplGlobal[7] end
        if (confStruct.kc) res.kc = metricsTuplGlobal[8] end
        if (confStruct.vol) res.vol = metricsTuplGlobal[9] end
        if (confStruct.mi) res.mi = metricsTuplGlobal[10] end
        if (confStruct.vi) res.vi = metricsTuplGlobal[11] end
    end
    if (confStruct.ic)
        res.ic = InterClassCorrKernel.calculateInterclassCorr(goldGPU, segmGPU, numberToLookFor)
    end
    if (confStruct.md)
        res.md = MeansMahalinobis.calculateMalahlinobisDistance(goldGPU, segmGPU, numberToLookFor)
    end

    return res
end#calcMetricGlobal

end
