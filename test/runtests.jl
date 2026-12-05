using Test

# Backend-agnostic tests: they run on the CPU everywhere, on Metal when `Metal.functional()`
# and on CUDA when `CUDA.functional()`.
include(joinpath(@__DIR__, "portable", "runPortableTests.jl"))

# The older test files need an NVIDIA GPU, Revise, PyCall, Conda and MONAI and include
# source files by path. They stay opt-in: MEDEVAL3D_LEGACY_CUDA_TESTS=true
function include_all_tests(dir)
    for (root, _, files) in walkdir(dir)
        occursin(joinpath(dir, "portable"), root) && continue
        for file in files
            if endswith(file, ".jl") && file != "runtests.jl"
                include(joinpath(root, file))
            end
        end
    end
end

if get(ENV, "MEDEVAL3D_LEGACY_CUDA_TESTS", "false") == "true"
    include_all_tests(@__DIR__)
end
