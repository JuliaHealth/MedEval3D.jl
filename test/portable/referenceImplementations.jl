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
