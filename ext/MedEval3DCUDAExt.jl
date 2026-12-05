"""
Kernels written directly against CUDA.jl (`@cuda`, static shared memory, warp shuffles,
the occupancy API). They load only when CUDA.jl is loaded next to MedEval3D:

    using MedEval3D, CUDA
    ext = MedEval3D.cudaExtension()
    ext.Housdorff, ext.TpfpfnKernel, ext.CUDAGpuUtils ...

The source files stay in `src/` and are included here unchanged.
"""
module MedEval3DCUDAExt

using MedEval3D
using CUDA
# modules of the main package the files below refer to as `..Name`
using MedEval3D: BitWiseUtils, BasicStructs, MainOverlap, RandIndex, ProbabilisticMetrics,
    VolumeMetric, InformationTheorhetic, MainAbstractions

const SRC = joinpath(dirname(@__DIR__), "src")

include(joinpath(SRC, "utils", "CUDAAtomicUtils.jl"))
include(joinpath(SRC, "utils", "CUDAGpuUtils.jl"))
include(joinpath(SRC, "utils", "IterationUtils.jl"))
include(joinpath(SRC, "utils", "ReductionUtils.jl"))
include(joinpath(SRC, "utils", "MemoryUtils.jl"))
include(joinpath(SRC, "distanceMetrics", "Housdorff", "verB", "MetaDataUtils.jl"))
include(joinpath(SRC, "distanceMetrics", "Housdorff", "verB", "ResultListUtils.jl"))

include(joinpath(SRC, "distanceMetrics", "Housdorff", "verB", "HFUtils.jl"))
include(joinpath(SRC, "distanceMetrics", "Housdorff", "verB", "PrepareArrtoBool.jl"))
include(joinpath(SRC, "distanceMetrics", "Housdorff", "verB", "WorkQueueUtils.jl"))
include(joinpath(SRC, "distanceMetrics", "Housdorff", "verB", "ProcessMainDataVerB.jl"))
include(joinpath(SRC, "distanceMetrics", "Housdorff", "verB", "ScanForDuplicates.jl"))
include(joinpath(SRC, "distanceMetrics", "Housdorff", "verB", "MetadataAnalyzePass.jl"))
include(joinpath(SRC, "distanceMetrics", "Housdorff", "verB", "MainLoopKernel.jl"))
include(joinpath(SRC, "distanceMetrics", "Housdorff", "verB", "Housdorff.jl"))

include(joinpath(SRC, "kernels", "TpfpfnKernel.jl"))

"""
CuArrays keep the original CUDA kernel for the confusion-matrix metrics. The thread and
block numbers come from the occupancy API; they are computed on the first call and cached
in `preparedDict` under the key 1.
"""
function MainAbstractions.confusionMetrics(::CUDABackend, preparedDict, confStruct, gold, segm, numberToLookFor)
    args, threads, blocks, metricsTuplGlobal = get!(preparedDict, 1) do
        TpfpfnKernel.prepareForconfusionTableMetricsNoSliceWise(confStruct)
    end
    TpfpfnKernel.getTpfpfnData!(gold, segm, args, threads, blocks, metricsTuplGlobal, numberToLookFor, confStruct)
    return metricsTuplGlobal
end

end#MedEval3DCUDAExt
