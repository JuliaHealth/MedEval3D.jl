module MedEval3D

include(joinpath("utils", "BitWiseUtils.jl"))
include(joinpath("structs", "BasicStructs.jl"))
include(joinpath("utils", "KAUtils.jl"))

include(joinpath("overLap", "MainOverlap.jl"))
include(joinpath("PairCounting", "RandIndex.jl"))

include(joinpath("Probabilistic", "ProbabilisticMetrics.jl"))
include(joinpath("InformationTheorhetic", "InformationTheorhetic.jl"))
include(joinpath("volume", "VolumeMetric.jl"))

# KernelAbstractions kernels, they run on any backend
include(joinpath("kernels", "ConfusionCounts.jl"))
include(joinpath("kernels", "InterClassCorrKernel.jl"))
include(joinpath("distanceMetrics", "MeansMahalinobis.jl"))
include(joinpath("losses", "Loss.jl"))
include(joinpath("MainAbstractions.jl"))

# The kernels written directly against CUDA.jl (the Hausdorff distance and the original
# true positive / false positive / false negative kernel) are loaded by the package
# extension MedEval3DCUDAExt once CUDA.jl is loaded, see `cudaExtension`.

"""
    cudaExtension()

The extension module that holds the CUDA.jl specific kernels (`Housdorff`, `TpfpfnKernel`,
`CUDAGpuUtils` ...), or `nothing` when CUDA.jl is not loaded.
"""
cudaExtension() = Base.get_extension(@__MODULE__, :MedEval3DCUDAExt)

end#MedEval3D
