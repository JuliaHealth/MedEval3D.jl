"""
Host-side helpers shared by the KernelAbstractions kernels.

Every kernel in this package that reduces over a volume follows one pattern: the
volume is split into chunks, one work item reduces one chunk into a slot of a small
`partials` array on the device, and the host adds the partials up. The pattern needs
no shared memory, no `@synchronize` and no atomics, so one kernel body runs on the
CPU, CUDA and Metal backends.
"""
module KAUtils
using KernelAbstractions

export commonBackend, matchLabel, chunkLayout, denseArray, DEFAULT_CHUNK

"number of array elements one work item reduces"
const DEFAULT_CHUNK = 1024

"""
    denseArray(a)

KernelAbstractions has no backend for `BitArray`, so a CPU mask such as `arr .> 0` is
unpacked to an `Array{Bool}`. Every other array is returned as it is.
"""
denseArray(a::BitArray) = Array(a)
denseArray(a) = a

"""
    commonBackend(a, b)

Backend both arrays live on. Throws when they are on different backends
(for example gold on the GPU and the segmentation on the CPU).
"""
function commonBackend(a, b)
    backendA = KernelAbstractions.get_backend(a)
    backendB = KernelAbstractions.get_backend(b)
    backendA == backendB || throw(ArgumentError(
        "both arrays need to be on the same backend, got $(backendA) and $(backendB)"))
    return backendA
end

"""
    matchLabel(arr, numberToLookFor)

The label converted to the element type of `arr`. Done on the host so the kernel compares
values of one type; Metal has no Float64, so a Float64 label must not reach the device.
"""
matchLabel(arr::AbstractArray{T}, numberToLookFor) where {T} = convert(T, numberToLookFor)

"""
    chunkLayout(n, chunk=DEFAULT_CHUNK)

`(chunk, ngroups)` so that `ngroups` work items of `chunk` elements cover `n` elements.
"""
function chunkLayout(n::Integer, chunk::Integer=DEFAULT_CHUNK)
    chunk = max(1, Int(chunk))
    return chunk, max(1, cld(Int(n), chunk))
end

end#KAUtils
