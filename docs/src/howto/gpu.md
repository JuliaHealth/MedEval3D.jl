# Run on a GPU

`calcMetricGlobal`, `confusionCounts` and the losses run on the device that holds their
two input arrays. Move both arrays to the device, and call the same functions.

Write the code once with a function that moves an array to the device. On the CPU that
function is `identity`:

```@example gpu
using MedEval3D, MedEval3D.BasicStructs, MedEval3D.MainAbstractions

toDevice = identity          # the CPU. `MtlArray` with Metal.jl, `CuArray` with CUDA.jl

reference = zeros(Float32, 64, 64, 32); reference[20:40, 20:40, 8:20] .= 1
prediction = zeros(Float32, 64, 64, 32); prediction[23:43, 20:40, 8:20] .= 1

conf = ConfigurtationStruct(dice=true, md=true)
res = calcMetricGlobal(prepareMetrics(conf), conf, toDevice(reference), toDevice(prediction), 1)
res.dice, res.md
```

## Apple Silicon

Install Metal.jl (`Pkg.add("Metal")`), then set `toDevice = MtlArray`. The block below is
not run when this site is built, because the build machine has no GPU. It was run on an
Apple M5 Pro with Metal.jl 1.13.0, with the output shown:

```julia
using Metal
toDevice = MtlArray
res = calcMetricGlobal(prepareMetrics(conf), conf, toDevice(reference), toDevice(prediction), 1)
res.dice, res.md
# (0.8571428571428571, 0.49543369430686224)
```

The two numbers equal the CPU result above.

Metal has no `Float64`. Keep the arrays in `Float32`, an integer type or `Bool`. The label
is converted to the element type of each array on the CPU, and the returned metrics are
`Float64` on every backend.

For the ten metrics the device only counts integers, so the CPU and the GPU return the same
`Float64` values bit for bit. The losses add `Float32` values on the device; the test suite
requires each backend to agree with a `Float64` reference within a relative error of 1e-5.

## NVIDIA

Install CUDA.jl and set `toDevice = CuArray`. CUDA.jl is a weak dependency: MedEval3D loads
its CUDA code as a package extension when CUDA.jl is loaded. With `CuArray` inputs the eight
confusion-matrix metrics use a kernel written directly against CUDA.jl, and the Hausdorff
distance, which exists for CUDA only, is reached through
[`MedEval3D.cudaExtension`](@ref). This path was not run for this page: the project has no
NVIDIA machine in CI.

## Both arrays on one device

Passing one array on the GPU and one on the CPU throws an `ArgumentError`. Arrays of
different size throw a `DimensionMismatch`. The message calls the reference the gold
standard and the prediction the segmentation:

```jldoctest
julia> using MedEval3D.ConfusionCounts

julia> confusionCounts(zeros(UInt8, 4, 4, 4), zeros(UInt8, 4, 4, 5), 1)
ERROR: DimensionMismatch: gold standard has size (4, 4, 4) and segmentation has size (4, 4, 5)
[...]
```
