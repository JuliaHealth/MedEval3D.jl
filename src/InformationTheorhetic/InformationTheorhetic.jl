"""
based on  https://github.com/Visceral-Project/EvaluateSegmentation/blob/master/source/MutualInformationMetric.h
"""
module InformationTheorhetic
using ..BasicStructs, Parameters

"p * log2(p) with the convention 0 * log2(0) = 0, so a constant mask has entropy 0"
plog2(p) = p > 0 ? p * log2(p) : 0.0

"""
    entropies(tn, tp, fp, fn)

`(H1, H2, H12)` in bits: the entropy of the gold standard mask, the entropy of the
segmentation mask and their joint entropy, from the four confusion counts.
"""
function entropies(tn, tp, fp, fn)
    # Float64 as in EvaluateSegmentation, which keeps every intermediate in a double
    tn, tp, fp, fn = Float64(tn), Float64(tp), Float64(fp), Float64(fn)
    n = tn + tp + fp + fn
    H1 = -(plog2((fn + tp) / n) + plog2((tn + fp) / n))
    H2 = -(plog2((fp + tp) / n) + plog2((tn + fn) / n))
    H12 = -(plog2(tn / n) + plog2(fn / n) + plog2(fp / n) + plog2(tp / n))
    return H1, H2, H12
end

"""
    mutualInformationMetr(tn, tp, fp, fn)::Float64

Mutual information `H1 + H2 - H12` of the two masks in bits, where `H1` and `H2` are the
entropies of the gold standard and of the segmentation and `H12` is their joint entropy
(Taha and Hanbury 2015). 0 when one of the masks is constant (empty or the whole volume);
`NaN` for a volume with no voxels.
"""
function mutualInformationMetr(tn,tp,fp, fn) ::Float64
    H1, H2, H12 = entropies(tn, tp, fp, fn)
    return H1+H2-H12
end #mutualInformationMetr

"""
    variationOfInformation(tn, tp, fp, fn)

Variation of information `H1 + H2 - 2 * MI` in bits (Taha and Hanbury 2015): the amount of
information lost and gained when changing from one mask to the other. 0 for identical
masks; `NaN` for a volume with no voxels.
"""
function variationOfInformation(tn,tp,fp, fn)
    H1, H2, H12 = entropies(tn, tp, fp, fn)
    # H1 + H2 - 2 * (H1 + H2 - H12), written so that identical masks (H1 == H2 == H12) give exactly 0
    return (H12 - H1) + (H12 - H2)
end#variationOfInformation

end #InformationTheorhetic