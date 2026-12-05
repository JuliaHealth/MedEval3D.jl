"""
Segmentation losses (Dice, Jaccard, binary cross entropy, Hausdorff distance transform)
written with KernelAbstractions, so they run on the backend the input arrays live on.

The reductions use the chunked pattern described in `KAUtils`: Float32 partial sums on
the device, added up in Float64 on the host.
"""
module Losses
using KernelAbstractions
using Statistics
using ..KAUtils

export dice_loss, jaccard_loss, cross_entropy_loss, hausdorffdt_loss, distance_transform_edt

# to match the dimensions of the monai library
function permute_data_format(x)
    dims = ndims(x)
    if dims == 4  # 2D case
        return permutedims(x, (4, 1, 2, 3))  # (C,H,W,N) -> (N,C,H,W)
    elseif dims == 5  # 3D case
        return permutedims(x, (5, 1, 2, 3, 4))  # (C,D,H,W,N) -> (N,C,D,H,W)
    end
end

# sum(input1 .* input2), one partial per chunk
@kernel function productSumPartialsKernel!(partials, @Const(input1), @Const(input2), chunk, total)
    g = @index(Global, Linear)
    first = (g - 1) * chunk + 1
    last = min(g * chunk, total)
    acc = 0.0f0
    @inbounds for i in first:last
        acc += input1[i] * input2[i]
    end
    @inbounds partials[g] = acc
end

# sum(input), one partial per chunk
@kernel function sumPartialsKernel!(partials, @Const(input), chunk, total)
    g = @index(Global, Linear)
    first = (g - 1) * chunk + 1
    last = min(g * chunk, total)
    acc = 0.0f0
    @inbounds for i in first:last
        acc += input[i]
    end
    @inbounds partials[g] = acc
end

# binary cross entropy summed over a chunk
@kernel function crossEntropyPartialsKernel!(partials, @Const(input), @Const(target), epsilon, chunk, total)
    g = @index(Global, Linear)
    first = (g - 1) * chunk + 1
    last = min(g * chunk, total)
    acc = 0.0f0
    @inbounds for i in first:last
        pred = clamp(input[i], epsilon, 1.0f0 - epsilon)
        target_val = target[i]
        acc += -target_val * log(pred) - (1.0f0 - target_val) * log(1.0f0 - pred)
    end
    @inbounds partials[g] = acc
end

"launches a partial-sum kernel over `total` elements and returns the Float64 total"
function reducePartials(kernel!, backend, total, args...)
    chunk, ngroups = chunkLayout(total)
    partials = KernelAbstractions.zeros(backend, Float32, ngroups)
    kernel!(backend)(partials, args..., chunk, total; ndrange=ngroups)
    KernelAbstractions.synchronize(backend)
    return sum(Float64, Array(partials))
end

sigmoid!(x) = (x .= 1.0f0 ./ (1.0f0 .+ exp.(-x)); x)

function checkLossInputs(input, target)
    @assert ndims(input) in (4, 5) "Input must be 4D or 5D"
    @assert size(input) == size(target) "Input and target must have the same shape"
    return commonBackend(input, target)
end

"""
    dice_loss(input, target; epsilon=1e-5, sigmoid=true)

`1 - (2 * sum(input .* target) + epsilon) / (sum(input) + sum(target) + epsilon)` over all
elements of two 4D or 5D Float32 arrays on the same backend. With `sigmoid=true` the
logistic function is applied to `input` first.
"""
function dice_loss(input::AbstractArray{Float32}, target::AbstractArray{Float32}; epsilon=1e-5, sigmoid=true)
    backend = checkLossInputs(input, target)

    input = permute_data_format(input)
    target = permute_data_format(target)

    if sigmoid
        sigmoid!(input)
    end

    total_elements = length(input)
    intersection = reducePartials(productSumPartialsKernel!, backend, total_elements, input, target)
    sum_input = reducePartials(sumPartialsKernel!, backend, total_elements, input)
    sum_target = reducePartials(sumPartialsKernel!, backend, total_elements, target)

    numerator = 2 * intersection + epsilon
    denominator = sum_input + sum_target + epsilon
    return 1 - numerator / denominator
end

"""
    jaccard_loss(input, target; epsilon=1e-5, sigmoid=true)

`1 - (intersection + epsilon) / (union + epsilon)` with
`intersection = sum(input .* target)` and `union = sum(input .+ target .- input .* target)`.
"""
function jaccard_loss(input::AbstractArray{Float32}, target::AbstractArray{Float32}; epsilon=1e-5, sigmoid=true)
    backend = checkLossInputs(input, target)

    input = permute_data_format(input)
    target = permute_data_format(target)

    if sigmoid
        sigmoid!(input)
    end

    total_elements = length(input)

    # union array: input + target - (input * target)
    union_input = similar(input)
    @. union_input = input + target - (input * target)

    intersection = reducePartials(productSumPartialsKernel!, backend, total_elements, input, target)
    union_sum = reducePartials(sumPartialsKernel!, backend, total_elements, union_input)

    return 1 - (intersection + epsilon) / (union_sum + epsilon)
end

"""
    cross_entropy_loss(input, target; epsilon=1e-5, sigmoid=true)

Mean binary cross entropy over all elements; predictions are clamped to
`[epsilon, 1 - epsilon]` before the logarithm.
"""
function cross_entropy_loss(input::AbstractArray{Float32}, target::AbstractArray{Float32}; epsilon=1e-5, sigmoid=true)
    backend = checkLossInputs(input, target)

    input = permute_data_format(input)
    target = permute_data_format(target)

    if sigmoid
        sigmoid!(input)
    end

    total_elements = length(input)
    total_ce = reducePartials(crossEntropyPartialsKernel!, backend, total_elements, input, target, Float32(epsilon))
    return total_ce / total_elements
end

# Hausdorff Loss

# one dimensional squared distance transform of the sampled function f (Felzenszwalb and
# Huttenlocher, "Distance Transforms of Sampled Functions"); v, z are work buffers
function squaredDistance1d!(d, f, v, z)
    n = length(f)
    k = 0
    @inbounds for q in 1:n
        isfinite(f[q]) || continue
        while k > 0
            s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * (q - v[k]))
            if s <= z[k]
                k -= 1
            else
                z[k+1] = s
                break
            end
        end
        k += 1
        v[k] = q
        k == 1 && (z[1] = -Inf)
    end
    if k == 0
        fill!(d, Inf)
        return d
    end
    j = 1
    @inbounds for q in 1:n
        while j < k && z[j+1] < q
            j += 1
        end
        d[q] = (q - v[j])^2 + f[v[j]]
    end
    return d
end

"""
    distance_transform_edt(mask::AbstractArray{Bool})

Exact Euclidean distance from every `true` element of `mask` to the nearest `false`
element, in units of array elements; `false` elements get 0. Same definition as
`scipy.ndimage.distance_transform_edt` with unit sampling. A mask without any `false`
element gives `Inf` everywhere. Runs on the CPU.
"""
function distance_transform_edt(mask::AbstractArray{Bool,N}) where {N}
    squared = [m ? Inf : 0.0 for m in mask]
    for dim in 1:N
        n = size(squared, dim)
        f = Vector{Float64}(undef, n)
        d = Vector{Float64}(undef, n)
        v = Vector{Int}(undef, n)
        z = Vector{Float64}(undef, n + 1)
        for line in eachslice(squared; dims=Tuple(setdiff(1:N, dim)))
            copyto!(f, line)
            squaredDistance1d!(d, f, v, z)
            copyto!(line, d)
        end
    end
    return sqrt.(squared)
end

"""
distance field of every (n, c) item of a 4D or 5D Bool array: distance to the border from
inside plus distance to the border from outside, 0 for items that are all true or all
false. Computed on the CPU and moved to `backend`.
"""
function distance_field(mask::AbstractArray{Bool}, backend)
    mask_cpu = Array(mask)
    nd = ndims(mask_cpu)
    N, C = size(mask_cpu)[1:2]
    out_cpu = zeros(Float32, size(mask_cpu))
    for n in 1:N, c in 1:C
        m = nd == 4 ? mask_cpu[n, c, :, :] : mask_cpu[n, c, :, :, :]
        if any(m) && !all(m)
            fg = Float32.(distance_transform_edt(m))
            bg = Float32.(distance_transform_edt(.!m))

            if nd == 4
                out_cpu[n, c, :, :] = fg + bg
            else
                out_cpu[n, c, :, :, :] = fg + bg
            end
        end
    end
    out = KernelAbstractions.allocate(backend, Float32, size(out_cpu))
    copyto!(out, out_cpu)
    return out
end

@kernel function hausdorffdt_loss_kernel(loss, @Const(pred), @Const(target), @Const(pred_dt), @Const(target_dt), α)
    i = @index(Global, Linear)
    @inbounds begin
        err = (pred[i] - target[i])^2
        dist = pred_dt[i]^α + target_dt[i]^α
        loss[i] = err * dist
    end
end

"""
    hausdorffdt_loss(input, target; α=2.0, sigmoid=false, include_background=false, reduction=:mean, batch=false)

Hausdorff distance transform loss (Karimi and Salcudean), the same formula as
`monai.losses.HausdorffDTLoss`: `(input - target)^2 * (dt(input)^α + dt(target)^α)`,
averaged over the spatial dimensions and reduced with `reduction` (`:mean`, `:sum`, `:none`).
Inputs use the layout `(C, H, W, N)` or `(C, D, H, W, N)`. With `include_background=false`
the first channel is dropped when there is more than one. The distance transforms are
computed on the CPU, the rest on the backend of the inputs.
"""
function hausdorffdt_loss(input::AbstractArray{Float32}, target::AbstractArray{Float32};
                              α::Real=2.0,
                              sigmoid::Bool=false,
                              include_background::Bool=false,
                              reduction::Symbol=:mean,
                              batch::Bool=false)

    @assert size(input) == size(target)
    @assert ndims(input) in (4, 5) "Input must be 4D or 5D"
    backend = commonBackend(input, target)

    input = permute_data_format(input)
    target = permute_data_format(target)

    if sigmoid
        sigmoid!(input)
    end

    # after the permute the layout is (N, C, spatial...), so dimension 2 is the channel
    if !include_background && size(input, 2) > 1
        # one colon per spatial dimension, so a 4D input stays 4D
        spatial = ntuple(_ -> Colon(), ndims(input) - 2)
        input = input[:, 2:end, spatial...]
        target = target[:, 2:end, spatial...]
    end

    pred_mask = input .> 0.5f0
    target_mask = target .> 0.5f0

    pred_dt = distance_field(pred_mask, backend)
    target_dt = distance_field(target_mask, backend)

    loss = similar(input)
    kernel = hausdorffdt_loss_kernel(backend)
    kernel(loss, input, target, pred_dt, target_dt, Float32(α); ndrange=length(loss))
    KernelAbstractions.synchronize(backend)

    # Determine reduction axes
    nd = ndims(input)
    reduce_axes = collect(3:nd)  # dims (3, 4, 5) for spatial
    if batch
        pushfirst!(reduce_axes, 1)  # add batch dimension
    end

    # Reduce over selected dims
    mean_f = mean(loss, dims=reduce_axes)
    all_f = mean_f  # no need to cat across channel dim yet

    # Final reduction across channel or batch
    if reduction == :mean
        return mean(all_f)
    elseif reduction == :sum
        return sum(all_f)
    elseif reduction == :none
        # Keep shape broadcastable
        spatial_dims = ntuple(i -> 1, nd - 2)
        return reshape(all_f, size(all_f, 1), size(all_f, 2), spatial_dims...)
    else
        error("Unsupported reduction mode: $reduction")
    end
end

end#Losses
