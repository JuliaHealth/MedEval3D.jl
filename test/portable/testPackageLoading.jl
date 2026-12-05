@testset "package loading" begin
    # CUDA is a weak dependency: loading MedEval3D alone does not load it
    @test !CUDA_LOADED_BY_PACKAGE

    if CUDA_INSTALLED
        # CUDA.jl loads on machines without an NVIDIA GPU, so the extension can be checked
        # anywhere; running its kernels needs CUDA.functional()
        @eval using CUDA
        ext = MedEval3D.cudaExtension()
        @test ext !== nothing
        for name in (:CUDAGpuUtils, :CUDAAtomicUtils, :IterationUtils, :ReductionUtils, :MemoryUtils,
            :TpfpfnKernel, :Housdorff, :MainLoopKernel, :MetadataAnalyzePass)
            @test isdefined(ext, name) && getfield(ext, name) isa Module
        end
        @test hasmethod(MedEval3D.MainAbstractions.confusionMetrics,
            Tuple{CUDA.CUDABackend,Any,Any,Any,Any,Any})
    else
        @test MedEval3D.cudaExtension() === nothing
    end
end
