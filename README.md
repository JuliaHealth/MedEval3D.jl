# MedEval3D

[![CI](https://github.com/JuliaHealth/MedEval3D.jl/actions/workflows/CI.yml/badge.svg?branch=master)](https://github.com/JuliaHealth/MedEval3D.jl/actions/workflows/CI.yml)
[![codecov](https://codecov.io/gh/JuliaHealth/MedEval3D.jl/branch/master/graph/badge.svg)](https://codecov.io/gh/JuliaHealth/MedEval3D.jl)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://juliahealth.org/MedEval3D.jl/dev)

Project with set of GPU accelerated medical segmentation metrics. The kernels are written with KernelAbstractions.jl and run on the CPU, on NVIDIA GPUs (CUDA.jl) and on Apple Silicon GPUs (Metal.jl). Mathemathical basis for metrics calculations are based on the work of the Taha et al. [1].

# Installation

MedEval3D needs Julia 1.10 or later.

```julia
using Pkg
Pkg.add("MedEval3D")
```

CUDA.jl and Metal.jl are not installed with the package. Add the one that matches your GPU when you want to run on it.

# Quick example

The Dice coefficient and the Mahalanobis distance of a 3 x 3 x 3 mask in which four voxels are missing, on the CPU:

```julia
using MedEval3D
using MedEval3D.BasicStructs
using MedEval3D.MainAbstractions

# the reference mask and the mask to score: two arrays of the same size
arrGold = ones(Float32, 3, 3, 3)
arrAlgo = ones(Float32, 3, 3, 3)
arrAlgo[1, 1, 1] = 0
arrAlgo[3, 3, 3] = 0
arrAlgo[3, 2, 3] = 0
arrAlgo[3, 2, 2] = 0
# to run on a GPU move both arrays to it first
# using CUDA;  arrGold = CuArray(arrGold);  arrAlgo = CuArray(arrAlgo)
# using Metal; arrGold = MtlArray(arrGold); arrAlgo = MtlArray(arrAlgo)

conf = ConfigurtationStruct(dice=true, md=true)   # the metrics to compute (the struct name is spelled this way)
numberToLookFor = 1                               # the label of the structure in both arrays

preparedDict = prepareMetrics(conf)
res = calcMetricGlobal(preparedDict, conf, arrGold, arrAlgo, numberToLookFor)

res.dice     # 0.92
res.md       # 0.12698106551657465
res.jaccard  # -1.0, a metric that was not requested
```

The arrays are compared voxel by voxel. MedEval3D takes no voxel spacing, origin or direction, so both masks have to be on the same grid before the call.

# Documentation

[juliahealth.org/MedEval3D.jl/dev](https://juliahealth.org/MedEval3D.jl/dev) has a tutorial, how-to guides (choosing metrics, multi-class masks, empty masks, losses, GPUs), the API reference and an explanation of what each metric measures with its formula. The sources are in `docs/`.

# Backends

`calcMetricGlobal` and the functions in `MedEval3D.Losses` run on the backend the two input arrays live on. Both arrays need to be on the same one.

| | CPU (`Array`) | CUDA (`CuArray`) | Metal (`MtlArray`) |
|---|---|---|---|
| Dice, Jaccard, global consistency error, volume similarity, adjusted Rand index, Cohen kappa, mutual information, variation of information | yes | yes, with a kernel written for CUDA.jl | yes |
| Interclass correlation | yes | not yet run | yes |
| Mahalanobis distance | yes | not yet run | yes |
| `dice_loss`, `jaccard_loss`, `cross_entropy_loss`, `hausdorffdt_loss` | yes | not yet run | yes |
| Hausdorff distance (`Housdorff` module) | no | yes | no |

The rows marked yes for both the CPU and Metal use KernelAbstractions kernels, which are tested on the CPU and on Metal. "Not yet run" marks the rows where a `CuArray` would use those same kernels through KernelAbstractions: that combination has not been run on an NVIDIA GPU. The CUDA column has no automated test, because CI has no NVIDIA GPU.

CUDA.jl is a weak dependency. `using MedEval3D` does not load it, and the kernels written directly against CUDA.jl (the Hausdorff distance and the confusion-matrix kernel that `CuArray` inputs use) load as a package extension once you run `using CUDA`. `MedEval3D.cudaExtension()` returns the module that holds them, for example `MedEval3D.cudaExtension().Housdorff`.

Metal has no Float64. Keep the input arrays in an integer type or Float32 on Metal; the label passed as `numberToLookFor` is converted to the element type of each array before it is sent to the device, and the returned metrics are Float64 on every backend. For the metrics the device only counts integers, so the CPU and Metal results are equal bit for bit. The losses sum Float32 values on the device, and the tests require each backend to match a Float64 CPU reference within 1e-5 relative.

# Tests

`]test MedEval3D` runs the tests in `test/portable` on the CPU and, when `Metal.functional()` or `CUDA.functional()` is true, on that GPU as well. Set `MEDEVAL3D_TEST_METAL=false` to keep the run on the CPU on a Mac; CI does. The test files outside `test/portable` need an NVIDIA GPU, PyCall and MONAI, and run only with `MEDEVAL3D_LEGACY_CUDA_TESTS=true`.

# Contributing

Bug reports and pull requests are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) describes how to report an issue, run the tests and build the documentation. The project follows the [JuliaHealth community standards](CODE_OF_CONDUCT.md).

# Details

Programming model is based on the two phase metric evaluation. 

First phase is invoked as a preparation step in order to calculate variables that are constant across kernel given image array dimensions. Those constants include thread block dimensions and number of required thread blocks to optimize occupancy using Occupancy API. Other constants are mainly related to precalculation of loop sizes and appropriate GPU memory allocations.  Preparation step is designed to be invoked once for each dataset and can be cached and reused given image array size and GPU hardware will not change.

Second phase is invoked with an image array and gold standard segmentation together with variables calculated in the preparation step. Additionally to enable reliable calculation in multiple function invocations all data stractures are set to initial values (ussually 0).

For more theory You may look into paper that is currently in development https://www.overleaf.com/project/60f54dd02d12a4796b60026d.
In case of any questions to this package or to the rest of medical segmentation framework (currently also visualization and segmentation tool at https://github.com/JuliaHealth/MedEye3d.jl) ask me on github or linkedIn https://www.linkedin.com/in/jakub-mitura-7b2013151/


For executing othe metrics we need to specify appropriate ConfigurtationStruct, we can do multiple metrics at once and it will run in similar time as single metric (most of the computations are reused)

First we need to specify input data
```
arrGold = CuArray(...) # 3 dimansional array (Array, CuArray or MtlArray) representing gold standard mask 
arrAlgo = CuArray(...) # 3 dimansional array on the same backend representing output of our algorithm - we want to compare it against gold standard ...
```

Next proper configuration
```
numberToLookFor = ... # number in arrGold and arrAlgo that is marking the structure of intrest for example 1 
conf = ConfigurtationStruct(...) # we set in the Configuration struct to true field representing metric of intrest - we can mark multiple to true or just one - reference in the end of read me file.
```
We invoke the preparation step - this needs to be invoked only once unless there is change in ConfigurtationStruct or in GPU hardware.

```
preparedDict=MainAbstractions.prepareMetrics(conf)
```
Last step is invoking metrics

```
res = calcMetricGlobal(preparedDict,conf,arrGold,arrAlgo,numberToLookFor)
```
Now we access the Result using the field name of the ResultMetrics struct (reference in the end)








Reference to ConfigurtationStruct and ResultMetrics
```
struct ConfigurtationStruct
    sliceWiseMetrics::Bool = false # not used by calcMetricGlobal
    dice::Bool = false #dice coefficient
    jaccard::Bool = false #jaccard coefficient
    gce::Bool = false #global consistency error
    vol::Bool = false# Volume metric
    randInd::Bool= false # Rand Index 
    ic::Bool= false # interclass correlation
    kc::Bool= false # Kohen Cappa
    mi::Bool= false # mutual information
    vi::Bool= false # variation Of Information
    md::Bool= false # mahalanobis distance
    hd::Bool= false # hausdorff distance, not computed by calcMetricGlobal
end

mutable struct ResultMetrics
    dice::Float64 = -1.0 #dice coefficient
    jaccard::Float64 =  -1.0 #jaccard coefficient
    gce::Float64 =  -1.0 #global consistency error
    vol::Float64 =  -1.0 # Volume metric
    randInd::Float64 = -1.0 # Rand Index 
    ic::Float64 = -1.0 # interclass correlation
    kc::Float64 = -1.0 # Kohen Cappa
    mi::Float64 = -1.0 # mutual information
    vi::Float64 = -1.0 # variation Of Information
    md::Float64 = -1.0 # mahalanobis distance
    hd::Float64 = -1.0 # hausdorff distance
end      
    
```
# Benchmarks 
All experiments were conducted on Windows PC (Intel Core I9 10th gen., GeforceRTX 3080),
and Data from CT-ORG [9] dataset, on image of size (512×512×826). Time needed to calculate
metrics was estimated in case of Julia code using BenchamrkTools.jl [10]. For testing python
libraries internal python module timeit was utilized. Results of experiments mentioned above
are summarized in Figure 1, and in Table 1. In all cases data was already in RAM memory for
CPU computation or in GPU memory for CUDA computations - hence memory transfer times
were not included.
As visible in the implementation of CUDA acceleration of described package in most cases
led to from 40 up to 214 times shorter execution times. The only exception is in case of CUDA
accelerated Monai Dice metric algorithm MedEval3D is slower (24.1 ms vs 52.8 ms) . However
from all of the metrics described Monai implements only Dice metric, although admittedly most
of others could be potentially calculated from Monai confusion matrix. What is also worth
pointing out is a field in a table named ”all Conf metr based” this tested calculating all of the
metrics jointly apart from interclass correlation and mahalanobis distance - time of execution
in such case both in case of MedEval3d and Pymia algorithms was similar to calculation of
just one of those metrics. This can be explained by the fact that in all of those cases the most
computation intensive work is related to calculation of confusion matrix, and this calculation is
reused in both packages between diffrent metrics.
11


![image](https://user-images.githubusercontent.com/53857487/159354927-8d4907f5-0137-4773-bc75-53134a76440e.png)
Figure 1: Comparison of median times needed to calculate given metrics in log scale,
for Monai only CUDA accelerated algorithm was taken into account. Dimensionality
of data was (512x512x826)



![image](https://user-images.githubusercontent.com/53857487/159355084-45608f86-89dd-4018-bca3-3eb3507f1109.png)


If You will find usefull my work please cite it

```
@Article{Mitura2021,
  author   = {Mitura, Jakub and Chrapko, Beata E.},
  journal  = {Zeszyty Naukowe WWSI},
  title    = {{3D Medical Segmentation Visualization in Julia with MedEye3d}},
  year     = {2021},
  number   = {25},
  pages    = {57--67},
  volume   = {15},
  doi      = {10.26348/znwwsi.25.57},
  keywords = {OpenGl, Computer Tomagraphy, PET/CT, medical image annotation, medical image visualization},
}


```




[1] Taha, A.A., Hanbury, A. Metrics for evaluating 3D medical image segmentation: analysis, selection, and tool. BMC Med Imaging 15, 29 (2015). https://doi.org/10.1186/s12880-015-0068-x


