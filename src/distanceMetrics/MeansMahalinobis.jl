"""
Mahalanobis distance between the voxels of the gold standard mask and of the segmentation
mask, as defined in Taha et al.: the distance between the two centroids under the pooled
covariance of the voxel coordinates,

    covariance = (scatter(gold) + scatter(segm)) / (count(gold) + count(segm))
    md         = sqrt((meanGold - meanSegm)' * inv(covariance) * (meanGold - meanSegm))

The kernel reduces every column of the volume (fixed y and z) to three integers: the number
of matching voxels, the sum of their x and the sum of their x^2. y and z are constant
inside a column, so all first and second moments of the coordinates follow from those
three on the host. The device does integer arithmetic only, so the moments are exact and
the CPU, CUDA and Metal backends give the same result bit for bit.
"""
module MeansMahalinobis
using KernelAbstractions
using LinearAlgebra
using ..KAUtils

export calculateMalahlinobisDistance, maskMoments

@kernel function columnMomentsKernel!(counts, sumsX, sumsXX, @Const(arr), label, nx)
    y, z = @index(Global, NTuple)
    count = Int32(0)
    sumX = Int64(0)
    sumXX = Int64(0)
    @inbounds for x in 1:nx
        if arr[x, y, z] == label
            count += Int32(1)
            sumX += x
            sumXX += x * x
        end
    end
    @inbounds counts[y, z] = count
    @inbounds sumsX[y, z] = sumX
    @inbounds sumsXX[y, z] = sumXX
end

"""
    maskMoments(arr, numberToLookFor)

Count, coordinate sums and scatter matrix of the voxels of the 3 dimensional `arr` that
equal `numberToLookFor`. Returns `(count, mean, scatter)` where `mean` is a 3 element
`Vector{Float64}` (NaN when the count is 0) and `scatter` the 3x3 matrix
`sum((p - mean) * (p - mean)')` over the matching voxels `p = (x, y, z)`.
"""
function maskMoments(arr::AbstractArray{T,3}, numberToLookFor) where {T}
    arr = denseArray(arr)
    backend = KernelAbstractions.get_backend(arr)
    nx, ny, nz = size(arr)
    counts = KernelAbstractions.zeros(backend, Int32, ny, nz)
    sumsX = KernelAbstractions.zeros(backend, Int64, ny, nz)
    sumsXX = KernelAbstractions.zeros(backend, Int64, ny, nz)
    columnMomentsKernel!(backend)(counts, sumsX, sumsXX, arr, matchLabel(arr, numberToLookFor), nx;
        ndrange=(ny, nz))
    KernelAbstractions.synchronize(backend)
    countsCPU, sumsXCPU, sumsXXCPU = Array(counts), Array(sumsX), Array(sumsXX)

    # Int128 keeps the moments exact for any volume that fits in memory
    n = Int128(0)
    sx = Int128(0); sy = Int128(0); sz = Int128(0)
    sxx = Int128(0); sxy = Int128(0); sxz = Int128(0)
    syy = Int128(0); syz = Int128(0); szz = Int128(0)
    @inbounds for z in 1:nz, y in 1:ny
        c = Int128(countsCPU[y, z])
        c == 0 && continue
        colX = Int128(sumsXCPU[y, z])
        n += c
        sx += colX; sy += y * c; sz += z * c
        sxx += sumsXXCPU[y, z]; sxy += y * colX; sxz += z * colX
        syy += Int128(y) * y * c; syz += Int128(y) * z * c; szz += Int128(z) * z * c
    end
    if n == 0
        return (count=0, mean=fill(NaN, 3), scatter=zeros(Float64, 3, 3))
    end
    # sum((p - mean)(p - mean)') = sum(p p') - sum(p) sum(p)' / n, numerator kept in integers
    centered(sab, sa, sb) = Float64(n * sab - sa * sb) / Float64(n)
    scatter = [centered(sxx, sx, sx) centered(sxy, sx, sy) centered(sxz, sx, sz);
               centered(sxy, sx, sy) centered(syy, sy, sy) centered(syz, sy, sz);
               centered(sxz, sx, sz) centered(syz, sy, sz) centered(szz, sz, sz)]
    mean = [Float64(sx) / Float64(n), Float64(sy) / Float64(n), Float64(sz) / Float64(n)]
    return (count=Int(n), mean=mean, scatter=scatter)
end

"""
    calculateMalahlinobisDistance(gold, segm, numberToLookFor)::Float64

Mahalanobis distance between the voxels equal to `numberToLookFor` in the 3 dimensional
arrays `gold` and `segm`. Returns `NaN` when one of the masks is empty or when the pooled
covariance is not positive definite (for example both masks inside one plane).
"""
function calculateMalahlinobisDistance(gold::AbstractArray{<:Any,3}, segm::AbstractArray{<:Any,3}, numberToLookFor)::Float64
    size(gold) == size(segm) || throw(DimensionMismatch(
        "gold standard has size $(size(gold)) and segmentation has size $(size(segm))"))
    commonBackend(denseArray(gold), denseArray(segm))
    momentsGold = maskMoments(gold, numberToLookFor)
    momentsSegm = maskMoments(segm, numberToLookFor)
    (momentsGold.count == 0 || momentsSegm.count == 0) && return NaN
    covariance = (momentsGold.scatter .+ momentsSegm.scatter) ./ (momentsGold.count + momentsSegm.count)
    factorization = cholesky(Symmetric(covariance); check=false)
    issuccess(factorization) || return NaN
    difference = momentsGold.mean .- momentsSegm.mean
    # covariance = L L', so difference' inv(covariance) difference = |L \ difference|^2
    return norm(factorization.L \ difference)
end

end#MeansMahalinobis
