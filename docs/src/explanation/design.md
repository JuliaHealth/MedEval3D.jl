# How the computation is organised

## One counting pass for eight metrics

Eight of the ten metrics are computed from one set of confusion counts. `calcMetricGlobal` counts
once for all of them and evaluates each requested formula on the CPU in `Float64`, so
asking for all eight costs about the same as asking for one. The interclass correlation of
a binary mask is a function of the same counts; it is computed by its own function, which
counts a second time. The Mahalanobis distance needs voxel coordinates and runs a different
kernel, once per mask.

## Chunked reductions

The kernels are written with KernelAbstractions.jl. Those for the confusion counts and the
losses follow one pattern. The volume is split into chunks of 1024 voxels. One work item (one run of the kernel body, the unit that KernelAbstractions executes in
parallel) reduces one chunk and writes its partial
result into its own slot of a small device array. The host copies that array back and adds
the partials up.

The pattern uses no shared memory, no atomics and no synchronisation between work items,
which is what lets a single kernel body run on CPU threads, on CUDA and on Metal.

For the confusion counts the partials are `UInt32` counters, added in `Int64` on the host.
The device does integer arithmetic only, so every backend returns the same counts and the
metrics derived from them are equal bit for bit across backends.

## Mahalanobis distance with integer moments

This kernel has one work item per column of the volume (fixed second and third index)
and reduces the column to three
integers: the number of voxels of the mask in the column, the sum of their first index and
the sum of its square. The second and third index are constant inside a column, so the
host builds all first and second moments of the coordinates from those three numbers, in
`Int128`. Mean and scatter matrix are exact up to the final conversion to `Float64`, and
the distance follows from a Cholesky factorisation of the pooled covariance.

## Losses

The losses reduce `Float32` values with the same chunked pattern and add the partials in
`Float64` on the host. The order of the additions differs between backends, so the results
are not equal bit for bit; the tests allow a relative difference of 1e-5. The distance transforms of the Hausdorff
loss always run on the CPU.

## CUDA as an extension

The package also has kernels written directly against CUDA.jl. Their files are in `src/`,
but the module does not include them: the package extension `ext/MedEval3DCUDAExt.jl`
does, when CUDA.jl is loaded. `using MedEval3D` alone does not load CUDA.jl. The extension
adds a method so that `CuArray` inputs use the CUDA.jl kernel for the confusion counts, and
it holds the Hausdorff distance kernel, which has no KernelAbstractions port.

`prepareMetrics` exists for that kernel: it returns the dictionary in which the extension
caches thread and block numbers from the CUDA occupancy API. On other backends the
dictionary stays empty.

## What the package does not do

- It takes no spacing, origin or direction and does not check that two masks share a grid.
  See [Score masks that carry spatial metadata](../howto/spatial_metadata.md).
- It reads no image files. Load the volumes with an image library and pass the arrays.
- It applies no threshold. A voxel belongs to a mask when it equals the label.
- `calcMetricGlobal` computes neither the Hausdorff distance nor per-slice metrics; the
  `hd` and `sliceWiseMetrics` fields of the configuration have no effect on it.
