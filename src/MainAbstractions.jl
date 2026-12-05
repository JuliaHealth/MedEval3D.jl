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
function created to prepare  kernel launch - required data is summarized in the ConfigurtationStruct
    confStruct- specified by the user - where is the summary of what metrics should be measured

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
executing metrics calculations
    preparedDict - dictionary created in the preparatory step
    confStruct- specified by the user - where is the summary of what metrics should be measured
    goldGPU,segmGPU - 3 dimensional arrays representing gold standard and output of our algorithm,
        both on the same KernelAbstractions backend (Array, CuArray, MtlArray ...)
    numberToLookFor - number representing the label of intrest in the arrays
"""
function calcMetricGlobal(preparedDict, confStruct, goldGPU, segmGPU, numberToLookFor)::ResultMetrics
    res = ResultMetrics()
    backend = commonBackend(goldGPU, segmGPU)

    if (isAnyConfusionMatrixMetric(confStruct))
        metricsTuplGlobal = confusionMetrics(backend, preparedDict, confStruct, goldGPU, segmGPU, numberToLookFor)
        res.dice = metricsTuplGlobal[4]
        res.jaccard = metricsTuplGlobal[5]
        res.gce = metricsTuplGlobal[6]
        res.randInd = metricsTuplGlobal[7]
        res.kc = metricsTuplGlobal[8]
        res.vol = metricsTuplGlobal[9]
        res.mi = metricsTuplGlobal[10]
        res.vi = metricsTuplGlobal[11]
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
