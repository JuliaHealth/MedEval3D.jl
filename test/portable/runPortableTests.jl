using Test
using Random
using LinearAlgebra
using KernelAbstractions
using MedEval3D
using MedEval3D.BasicStructs, MedEval3D.MainAbstractions
using MedEval3D.ConfusionCounts, MedEval3D.InterClassCorrKernel, MedEval3D.MeansMahalinobis
using MedEval3D.Losses

# `using MedEval3D` must not pull CUDA.jl in
const CUDA_LOADED_BY_PACKAGE = any(k -> k.name == "CUDA", keys(Base.loaded_modules))

# name => function moving a CPU array to the backend
const BACKENDS = Pair{String,Any}["CPU" => identity]

# CUDA.jl is loaded before Metal.jl. With Metal 1.9 and CUDA 5.11 on Julia 1.12, loading them
# the other way round makes the first Metal kernel fail with "Not implemented" from
# `GPUCompiler.runtime_module` whenever the Metal runtime library is not cached yet.
const CUDA_INSTALLED = Base.find_package("CUDA") !== nothing
const CUDA_FUNCTIONAL = CUDA_INSTALLED && try
        @eval using CUDA
        CUDA.functional()
    catch err
        @warn "CUDA.jl did not load" exception = err
        false
    end

# MEDEVAL3D_TEST_METAL=false keeps the suite on the CPU on a Mac
const METAL_FUNCTIONAL = Sys.isapple() && Sys.ARCH === :aarch64 &&
    get(ENV, "MEDEVAL3D_TEST_METAL", "true") == "true" &&
    Base.find_package("Metal") !== nothing && try
        @eval using Metal
        Metal.functional()
    catch err
        @warn "Metal.jl did not load" exception = err
        false
    end
METAL_FUNCTIONAL && push!(BACKENDS, "Metal" => (x -> Metal.MtlArray(x)))
CUDA_FUNCTIONAL && push!(BACKENDS, "CUDA" => (x -> CUDA.CuArray(x)))

@info "MedEval3D portable tests" backends = first.(BACKENDS) METAL_FUNCTIONAL CUDA_FUNCTIONAL

include("referenceImplementations.jl")

@testset "MedEval3D portable" begin
    include("testPackageLoading.jl")
    include("testHostUtils.jl")
    include("testFormulas.jl")
    include("testConfusionCounts.jl")
    include("testMetrics.jl")
    include("testEdgeCases.jl")
    include("testMahalanobis.jl")
    include("testLosses.jl")
    include("testLossesReference.jl")
end
