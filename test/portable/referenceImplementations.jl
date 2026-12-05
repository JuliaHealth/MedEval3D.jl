# Plain CPU reference implementations, written from the definitions in
# Taha and Hanbury, "Metrics for evaluating 3D medical image segmentation" (2015)
# and independent of the kernels under test.

function refCounts(gold, segm, label)
    g = gold .== label
    s = segm .== label
    return (tp=count(g .& s), fp=count(.!g .& s), fn=count(g .& .!s), tn=count(.!g .& .!s))
end

refDice(tp, fp, fn, tn) = 2tp / (2tp + fp + fn)
refJaccard(tp, fp, fn, tn) = tp / (tp + fp + fn)
refVolume(tp, fp, fn, tn) = 1 - abs(fn - fp) / (2tp + fp + fn)

function refGce(tp, fp, fn, tn)
    n = tp + fp + fn + tn
    e1 = fn * (fn + 2tp) / (tp + fn) + fp * (fp + 2tn) / (tn + fp)
    e2 = fp * (fp + 2tp) / (tp + fp) + fn * (fn + 2tn) / (tn + fn)
    return min(e1, e2) / n
end

# adjusted Rand index (Hubert and Arabie) of the 2x2 contingency table, from pair counts
function refAdjustedRand(tp, fp, fn, tn)
    pairs(x) = x * (x - 1) / 2
    n = tp + fp + fn + tn
    index = pairs(tp) + pairs(fp) + pairs(fn) + pairs(tn)
    rows = pairs(tp + fn) + pairs(fp + tn)      # gold standard set / not set
    cols = pairs(tp + fp) + pairs(fn + tn)      # segmentation set / not set
    expected = rows * cols / pairs(n)
    return (index - expected) / ((rows + cols) / 2 - expected)
end

function refKappa(tp, fp, fn, tn)
    n = tp + fp + fn + tn
    agreement = tp + tn
    chance = ((tn + fn) * (tn + fp) + (fp + tp) * (fn + tp)) / n
    return (agreement - chance) / (n - chance)
end

plog2(p) = p == 0 ? 0.0 : p * log2(p)

function refMutualInformation(tp, fp, fn, tn)
    n = tp + fp + fn + tn
    h1 = -(plog2((tp + fn) / n) + plog2((tn + fp) / n))
    h2 = -(plog2((tp + fp) / n) + plog2((tn + fn) / n))
    h12 = -(plog2(tp / n) + plog2(fp / n) + plog2(fn / n) + plog2(tn / n))
    return h1 + h2 - h12
end

function refVariationOfInformation(tp, fp, fn, tn)
    n = tp + fp + fn + tn
    h1 = -(plog2((tp + fn) / n) + plog2((tn + fp) / n))
    h2 = -(plog2((tp + fp) / n) + plog2((tn + fn) / n))
    return h1 + h2 - 2 * refMutualInformation(tp, fp, fn, tn)
end

# voxel by voxel, as in EvaluateSegmentation's InterclassCorrelationMetric
function refInterclassCorr(gold, segm, label)
    g = Float64.(gold .== label)
    s = Float64.(segm .== label)
    n = length(g)
    grandMean = (sum(g) / n + sum(s) / n) / 2
    ssw = 0.0
    ssb = 0.0
    for i in eachindex(g)
        m = (g[i] + s[i]) / 2
        ssw += (g[i] - m)^2 + (s[i] - m)^2
        ssb += (m - grandMean)^2
    end
    ssw = ssw / n
    ssb = ssb / (n - 1) * 2
    return (ssb - ssw) / (ssb + ssw)
end

# distance between the centroids under the pooled covariance of the voxel coordinates
function refMahalanobis(gold, segm, label)
    coords(arr) = [Float64(I[d]) for I in findall(==(label), arr), d in 1:3]
    function meanAndScatter(points)
        mu = vec(sum(points; dims=1)) ./ size(points, 1)
        centered = points .- mu'
        return mu, centered' * centered
    end
    pg, ps = coords(gold), coords(segm)
    mg, sg = meanAndScatter(pg)
    ms, ss = meanAndScatter(ps)
    covariance = (sg .+ ss) ./ (size(pg, 1) + size(ps, 1))
    d = mg .- ms
    return sqrt(dot(d, covariance \ d))
end

# brute force Euclidean distance of every true element to the nearest false element
function refDistanceTransform(mask)
    falses = findall(!, mask)
    out = zeros(Float64, size(mask))
    for I in findall(mask)
        out[I] = sqrt(minimum(sum(abs2, Tuple(I - J)) for J in falses))
    end
    return out
end

refSigmoid(x) = 1 / (1 + exp(-x))

# ---------------------------------------------------------------------------------------------
# Exact references: Rational{BigInt} arithmetic has no rounding and no overflow, whatever the
# size of the counts. Only for tables where no denominator is 0.

exactCounts(tp, fp, fn, tn) = (big(tp) // 1, big(fp) // 1, big(fn) // 1, big(tn) // 1)

function exactDice(tp, fp, fn, tn)
    tp, fp, fn, tn = exactCounts(tp, fp, fn, tn)
    return 2tp / (2tp + fp + fn)
end

function exactJaccard(tp, fp, fn, tn)
    tp, fp, fn, tn = exactCounts(tp, fp, fn, tn)
    return tp / (tp + fp + fn)
end

function exactVolume(tp, fp, fn, tn)
    tp, fp, fn, tn = exactCounts(tp, fp, fn, tn)
    return 1 - abs(fn - fp) / (2tp + fp + fn)
end

function exactGce(tp, fp, fn, tn)
    tp, fp, fn, tn = exactCounts(tp, fp, fn, tn)
    n = tp + fp + fn + tn
    e1 = fn * (fn + 2tp) / (tp + fn) + fp * (fp + 2tn) / (tn + fp)
    e2 = fp * (fp + 2tp) / (tp + fp) + fn * (fn + 2tn) / (tn + fn)
    return min(e1, e2) / n
end

function exactAdjustedRand(tp, fp, fn, tn)
    tp, fp, fn, tn = exactCounts(tp, fp, fn, tn)
    pairs(x) = x * (x - 1) / 2
    index = pairs(tp) + pairs(fp) + pairs(fn) + pairs(tn)
    rows = pairs(tp + fn) + pairs(fp + tn)
    cols = pairs(tp + fp) + pairs(fn + tn)
    expected = rows * cols / pairs(tp + fp + fn + tn)
    return (index - expected) / ((rows + cols) / 2 - expected)
end

function exactKappa(tp, fp, fn, tn)
    tp, fp, fn, tn = exactCounts(tp, fp, fn, tn)
    n = tp + fp + fn + tn
    chance = ((tn + fn) * (tn + fp) + (fp + tp) * (fn + tp)) / n
    return (tp + tn - chance) / (n - chance)
end

function exactInterclassCorr(tp, fp, fn, tn)
    tp, fp, fn, tn = exactCounts(tp, fp, fn, tn)
    n = tp + fp + fn + tn
    grandMean = (2tp + fp + fn) / (2n)
    ssw = (fp + fn) / (2n)
    ssb = 2 * (tp * (1 - grandMean)^2 + (fp + fn) * (1 // 2 - grandMean)^2 + tn * grandMean^2) / (n - 1)
    return (ssb - ssw) / (ssb + ssw)
end

# ---------------------------------------------------------------------------------------------
# References computed from the voxels with a formula other than the one the package uses.

# adjusted Rand index by visiting every pair of voxels (Taha and Hanbury 2015, the pair counts
# a, b, c, d); quadratic in the number of voxels, for small volumes only
function refAdjustedRandPairs(gold, segm, label)
    g = vec(Array(gold) .== label)
    s = vec(Array(segm) .== label)
    a = b = c = d = 0
    for i in 1:length(g)-1, j in i+1:length(g)
        sameGold = g[i] == g[j]
        sameSegm = s[i] == s[j]
        if sameGold && sameSegm
            a += 1
        elseif sameGold
            b += 1
        elseif sameSegm
            c += 1
        else
            d += 1
        end
    end
    return 2 * (a * d - b * c) / ((a + b) * (b + d) + (a + c) * (c + d))
end

# joint and marginal probabilities of the two binary masks
function refJointProbabilities(gold, segm, label)
    g = vec(Array(gold) .== label)
    s = vec(Array(segm) .== label)
    joint = [count((g .== x) .& (s .== y)) / length(g) for x in (false, true), y in (false, true)]
    return joint, vec(sum(joint; dims=2)), vec(sum(joint; dims=1))
end

# mutual information from its definition, sum p(x, y) log2(p(x, y) / (p(x) p(y)))
function refMutualInformationVoxels(gold, segm, label)
    joint, pg, ps = refJointProbabilities(gold, segm, label)
    return sum(joint[x, y] == 0 ? 0.0 : joint[x, y] * log2(joint[x, y] / (pg[x] * ps[y])) for x in 1:2, y in 1:2)
end

# variation of information as the sum of the two conditional entropies, H(G | S) + H(S | G)
function refVariationOfInformationVoxels(gold, segm, label)
    joint, pg, ps = refJointProbabilities(gold, segm, label)
    return -sum(joint[x, y] == 0 ? 0.0 : joint[x, y] * (log2(joint[x, y] / pg[x]) + log2(joint[x, y] / ps[y]))
                for x in 1:2, y in 1:2)
end

# Cohen kappa from the observed and the chance agreement of the two masks
function refKappaVoxels(gold, segm, label)
    g = vec(Array(gold) .== label)
    s = vec(Array(segm) .== label)
    observed = count(g .== s) / length(g)
    pg, ps = count(g) / length(g), count(s) / length(s)
    chance = pg * ps + (1 - pg) * (1 - ps)
    return (observed - chance) / (1 - chance)
end

# overlap measures written with set sizes instead of the confusion counts
function refSetOverlap(gold, segm, label)
    g = Array(gold) .== label
    s = Array(segm) .== label
    intersection, sizeGold, sizeSegm = count(g .& s), count(g), count(s)
    return (dice=2 * intersection / (sizeGold + sizeSegm),
        jaccard=intersection / count(g .| s),
        vol=1 - abs(sizeGold - sizeSegm) / (sizeGold + sizeSegm))
end

# Mahalanobis distance in physical coordinates: voxel index I maps to
# origin + direction * (spacing .* (I - 1)), as in ITK and MedImages
function refMahalanobisPhysical(gold, segm, label; spacing, direction, origin)
    function coords(arr)
        points = [collect(origin) .+ direction * (collect(spacing) .* (collect(Tuple(I)) .- 1.0))
                  for I in findall(==(label), arr)]
        return permutedims(reduce(hcat, points))
    end
    function meanAndScatter(points)
        mu = vec(sum(points; dims=1)) ./ size(points, 1)
        centered = points .- mu'
        return mu, centered' * centered
    end
    pg, ps = coords(gold), coords(segm)
    mg, sg = meanAndScatter(pg)
    ms, ss = meanAndScatter(ps)
    covariance = (sg .+ ss) ./ (size(pg, 1) + size(ps, 1))
    d = mg .- ms
    return sqrt(dot(d, covariance \ d))
end

# Hausdorff distance transform loss (Karimi and Salcudean 2019), from the formula in the
# docstring of `hausdorffdt_loss`, with the brute force distance transform above.
# `input` holds probabilities in the layout (C, spatial..., N).
function refHausdorffDT(input, target; α=2.0, includeBackground=false, reduction=:mean, batch=false)
    p, t = Float64.(input), Float64.(target)
    nd = ndims(p)
    channels = (includeBackground || size(p, 1) == 1) ? (1:size(p, 1)) : (2:size(p, 1))
    field(mask) = (any(mask) && !all(mask)) ? refDistanceTransform(mask) .+ refDistanceTransform(.!mask) : zeros(size(mask))
    perItem = zeros(size(p, nd), length(channels))      # (N, C)
    for n in 1:size(p, nd), (k, c) in enumerate(channels)
        pp = selectdim(selectdim(p, nd, n), 1, c)
        tt = selectdim(selectdim(t, nd, n), 1, c)
        distance = field(pp .> 0.5) .^ α .+ field(tt .> 0.5) .^ α
        perItem[n, k] = sum((pp .- tt) .^ 2 .* distance) / length(pp)
    end
    batch && (perItem = sum(perItem; dims=1) ./ size(perItem, 1))
    reduction == :mean && return sum(perItem) / length(perItem)
    reduction == :sum && return sum(perItem)
    return perItem
end
