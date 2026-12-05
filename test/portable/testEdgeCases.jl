# Masks a metric library has to get right: empty, identical, disjoint, a single voxel, thin and
# non-cubic volumes, several labels in one volume. Everything goes through `calcMetricGlobal`
# on every backend. Expected values are worked out in the comments or come from the voxel-wise
# references in referenceImplementations.jl.

const ALL_METRICS = ConfigurtationStruct(dice=true, jaccard=true, gce=true, vol=true, randInd=true,
    ic=true, kc=true, mi=true, vi=true, md=true)

scoreAll(toBackend, gold, segm, label=1) =
    calcMetricGlobal(prepareMetrics(ALL_METRICS), ALL_METRICS, toBackend(gold), toBackend(segm), label)

binaryEntropy(p) = -(p * log2(p) + (1 - p) * log2(1 - p))

# the ten metrics against references that work on the voxels (not on the confusion counts)
function testAgainstVoxelReferences(res, gold, segm, label; md=true)
    sets = refSetOverlap(gold, segm, label)
    @test res.dice ≈ sets.dice rtol = 1e-12
    @test res.jaccard ≈ sets.jaccard rtol = 1e-12
    @test res.vol ≈ sets.vol rtol = 1e-12
    @test res.randInd ≈ refAdjustedRandPairs(gold, segm, label) rtol = 1e-10 atol = 1e-12
    @test res.kc ≈ refKappaVoxels(gold, segm, label) rtol = 1e-10 atol = 1e-12
    @test res.mi ≈ refMutualInformationVoxels(gold, segm, label) atol = 1e-12
    @test res.vi ≈ refVariationOfInformationVoxels(gold, segm, label) atol = 1e-12
    @test res.ic ≈ refInterclassCorr(gold, segm, label) rtol = 1e-10
    counts = refCounts(gold, segm, label)
    @test res.gce ≈ Float64(exactGce(counts.tp, counts.fp, counts.fn, counts.tn)) rtol = 1e-12
    md && @test res.md ≈ refMahalanobis(gold, segm, label) rtol = 1e-9
end

@testset "edge cases through calcMetricGlobal" begin
    # a non-cubic volume: 6 x 9 x 4 = 216 voxels
    dims = (6, 9, 4)
    empty = zeros(UInt8, dims)
    full = ones(UInt8, dims)
    box = zeros(UInt8, dims); box[2:4, 3:6, 2:3] .= 1          # 3 * 4 * 2 = 24 voxels
    shifted = zeros(UInt8, dims); shifted[3:5, 5:8, 2:3] .= 1  # 24 voxels, 8 of them in `box`
    corner = zeros(UInt8, dims); corner[5:6, 8:9, 4] .= 1      # 4 voxels, none in `box`
    single = zeros(UInt8, dims); single[3, 4, 2] = 1
    neighbour = zeros(UInt8, dims); neighbour[4, 4, 2] = 1
    half = zeros(UInt8, dims); half[1:3, :, :] .= 1            # 108 voxels

    for (name, toBackend) in BACKENDS
        @testset "$name" begin
            @testset "identical masks" begin
                res = scoreAll(toBackend, box, box)
                @test res.dice == 1.0
                @test res.jaccard == 1.0
                @test res.vol == 1.0
                @test res.gce == 0.0
                @test res.randInd == 1.0
                @test res.kc == 1.0
                @test res.ic == 1.0
                @test res.mi ≈ binaryEntropy(24 / 216) rtol = 1e-13   # the entropy of the mask
                @test res.vi == 0.0
                @test res.md == 0.0
            end

            @testset "both masks empty" begin
                res = scoreAll(toBackend, empty, empty)
                # 0 / 0 in the formula: reported as NaN
                @test isnan(res.dice) && isnan(res.jaccard) && isnan(res.vol)
                @test isnan(res.gce) && isnan(res.kc) && isnan(res.ic)
                @test isnan(res.md)              # no voxel, so no centroid
                @test res.randInd == 0.0
                @test res.mi == 0.0 && res.vi == 0.0
            end

            @testset "both masks fill the volume" begin
                res = scoreAll(toBackend, full, full)
                @test res.dice == 1.0 && res.jaccard == 1.0 && res.vol == 1.0
                @test isnan(res.gce) && isnan(res.kc) && isnan(res.ic)
                @test res.randInd == 0.0
                @test res.mi == 0.0 && res.vi == 0.0
                @test res.md == 0.0
            end

            @testset "empty segmentation, 24 voxel gold standard" begin
                res = scoreAll(toBackend, box, empty)
                @test res.dice == 0.0 && res.jaccard == 0.0
                @test res.vol == 0.0                  # 1 - 24 / 24
                @test res.kc == 0.0 && res.randInd == 0.0
                @test res.mi == 0.0
                @test res.vi ≈ binaryEntropy(24 / 216) rtol = 1e-13
                @test res.ic ≈ refInterclassCorr(box, empty, 1) rtol = 1e-12
                @test isnan(res.gce)
                @test isnan(res.md)
                # the same pair with the roles swapped
                swapped = scoreAll(toBackend, empty, box)
                for field in (:dice, :jaccard, :vol, :kc, :randInd, :mi, :vi, :ic)
                    @test getfield(swapped, field) == getfield(res, field)
                end
                @test isnan(swapped.gce) && isnan(swapped.md)
            end

            @testset "disjoint masks" begin
                res = scoreAll(toBackend, box, corner)
                @test res.dice == 0.0 && res.jaccard == 0.0
                @test res.vol ≈ 1 - 20 / 28 rtol = 1e-14       # 24 and 4 voxels
                @test res.kc < 0 && res.ic < 0 && res.randInd < 0
                testAgainstVoxelReferences(res, box, corner, 1)
            end

            @testset "partial overlap" begin
                res = scoreAll(toBackend, box, shifted)
                # 8 common voxels, 16 only in each mask
                @test res.dice ≈ 16 / 48 rtol = 1e-14
                @test res.jaccard ≈ 8 / 40 rtol = 1e-14
                @test res.vol == 1.0
                testAgainstVoxelReferences(res, box, shifted, 1)
            end

            @testset "single voxel" begin
                res = scoreAll(toBackend, single, single)
                @test res.dice == 1.0 && res.jaccard == 1.0 && res.vol == 1.0
                @test res.gce == 0.0 && res.randInd == 1.0 && res.kc == 1.0 && res.ic == 1.0
                @test res.mi ≈ binaryEntropy(1 / 216) rtol = 1e-13
                @test res.vi == 0.0
                # one voxel has no spread, the pooled covariance is the zero matrix
                @test isnan(res.md)

                res = scoreAll(toBackend, single, neighbour)
                @test res.dice == 0.0 && res.jaccard == 0.0
                @test res.vol == 1.0                  # equal volumes
                @test isnan(res.md)
                testAgainstVoxelReferences(res, single, neighbour, 1; md=false)
            end

            @testset "complementary masks" begin
                res = scoreAll(toBackend, half, 0x01 .- half)
                @test res.dice == 0.0 && res.jaccard == 0.0
                @test res.vol == 1.0
                @test res.kc == -1.0
                @test res.ic ≈ -1.0 rtol = 1e-12
                @test res.gce == 1.0
                # each mask determines the other: one bit shared, nothing lost
                @test res.mi == 1.0 && res.vi == 0.0
                @test res.randInd ≈ 1.0 rtol = 1e-12
            end

            @testset "gold standard fills the volume" begin
                res = scoreAll(toBackend, full, half)
                @test res.dice ≈ 2 * 108 / (216 + 108) rtol = 1e-14
                @test res.jaccard == 0.5
                @test res.mi == 0.0
                @test res.vi == 1.0                   # entropy of the half-filled mask
                @test res.kc == 0.0 && res.randInd == 0.0
                @test isnan(res.gce)
            end

            @testset "symmetry and axis order" begin
                res = scoreAll(toBackend, box, shifted)
                swapped = scoreAll(toBackend, shifted, box)
                for field in fieldnames(ResultMetrics)
                    @test getfield(swapped, field) ≈ getfield(res, field) rtol = 1e-12
                end
                # the same masks stored with another axis order (4 x 6 x 9)
                permuted = scoreAll(toBackend, permutedims(box, (3, 1, 2)), permutedims(shifted, (3, 1, 2)))
                for field in fieldnames(ResultMetrics)
                    @test getfield(permuted, field) ≈ getfield(res, field) rtol = 1e-12
                end
            end

            @testset "thin volumes" begin
                for thinDims in ((1, 1, 40), (40, 1, 1), (1, 40, 1), (2, 1, 30))
                    Random.seed!(sum(thinDims))
                    gold = rand(UInt8.(0:1), thinDims)
                    segm = rand(UInt8.(0:1), thinDims)
                    gold[1] = 1; segm[1] = 1; gold[end] = 0; segm[end] = 0
                    conf = ConfigurtationStruct(dice=true, jaccard=true, vol=true, md=true)
                    res = calcMetricGlobal(prepareMetrics(conf), conf, toBackend(gold), toBackend(segm), 1)
                    sets = refSetOverlap(gold, segm, 1)
                    @test res.dice ≈ sets.dice rtol = 1e-14
                    @test res.jaccard ≈ sets.jaccard rtol = 1e-14
                    @test res.vol ≈ sets.vol rtol = 1e-14
                    # all voxels on one line or in one plane: singular covariance
                    @test isnan(res.md)
                end
                # a volume of one voxel that is set in both masks
                conf = ConfigurtationStruct(dice=true, jaccard=true, vol=true, md=true)
                oneVoxel = ones(UInt8, 1, 1, 1)
                res = calcMetricGlobal(prepareMetrics(conf), conf, toBackend(oneVoxel), toBackend(oneVoxel), 1)
                @test res.dice == 1.0 && res.jaccard == 1.0 && res.vol == 1.0
                @test isnan(res.md)
            end

            @testset "volumes around the chunk size" begin
                # one work item reduces DEFAULT_CHUNK = 1024 voxels
                for n in (1023, 1024, 1025, 2048, 2049)
                    Random.seed!(n)
                    gold = rand(UInt8.(0:1), n, 1, 1)
                    segm = rand(UInt8.(0:1), n, 1, 1)
                    @test confusionCounts(toBackend(gold), toBackend(segm), 1) == refCounts(gold, segm, 1)
                end
            end

            @testset "several labels in one volume" begin
                Random.seed!(77)
                gold = rand(UInt8.(0:3), 7, 5, 6)
                segm = copy(gold)
                changed = rand(Float32, size(gold)) .< 0.3f0
                segm[changed] .= rand(UInt8.(0:3), count(changed))
                for label in 0:3
                    res = scoreAll(toBackend, gold, segm, label)
                    testAgainstVoxelReferences(res, gold, segm, label)
                end
                # label 9 is in neither array: the same result as two empty masks
                res = scoreAll(toBackend, gold, segm, 9)
                @test isnan(res.dice) && res.mi == 0.0 && isnan(res.md)
                # the label is converted to the element type of the arrays
                @test_throws InexactError scoreAll(toBackend, gold, segm, 300)
                @test_throws InexactError scoreAll(toBackend, gold, segm, 1.5)
            end

            @testset "a voxel is in the mask only when it equals the label" begin
                # probabilities are not thresholded: 0.9 is not the label 1
                gold = ones(Float32, 3, 4, 5)
                probabilities = fill(0.9f0, 3, 4, 5)
                probabilities[1, 1, 1] = 1.0f0
                @test confusionCounts(toBackend(gold), toBackend(probabilities), 1) == (tp=1, fp=0, fn=59, tn=0)
                # thresholded on the CPU first, they score as a mask
                thresholded = Float32.(probabilities .> 0.5f0)
                @test confusionCounts(toBackend(gold), toBackend(thresholded), 1) == (tp=60, fp=0, fn=0, tn=0)
            end

            @testset "arrays that are not 3 dimensional" begin
                conf = ConfigurtationStruct(dice=true, ic=true)
                gold2d = UInt8[1 1 0; 0 1 0]
                segm2d = UInt8[1 0 0; 0 1 1]
                res = calcMetricGlobal(prepareMetrics(conf), conf, toBackend(gold2d), toBackend(segm2d), 1)
                @test res.dice ≈ 2 * 2 / (3 + 3) rtol = 1e-14
                @test res.ic ≈ refInterclassCorr(gold2d, segm2d, 1) rtol = 1e-12
                gold4d = reshape(repeat(UInt8[1, 0, 1, 1], 6), 2, 3, 2, 2)
                segm4d = reshape(repeat(UInt8[1, 1, 0, 1], 6), 2, 3, 2, 2)
                res = calcMetricGlobal(prepareMetrics(conf), conf, toBackend(gold4d), toBackend(segm4d), 1)
                @test res.dice ≈ 2 * 12 / (18 + 18) rtol = 1e-14
                # the Mahalanobis distance is defined for 3 dimensional arrays only
                confMd = ConfigurtationStruct(md=true)
                @test_throws MethodError calcMetricGlobal(prepareMetrics(confMd), confMd, toBackend(gold2d), toBackend(segm2d), 1)
            end

            @testset "size mismatch" begin
                other = zeros(UInt8, 9, 6, 4)       # the same number of voxels, another shape
                for conf in (ConfigurtationStruct(dice=true), ConfigurtationStruct(ic=true), ConfigurtationStruct(md=true))
                    @test_throws DimensionMismatch calcMetricGlobal(prepareMetrics(conf), conf, toBackend(box), toBackend(other), 1)
                end
            end
        end
    end
end

@testset "what calcMetricGlobal fills in" begin
    gold = zeros(UInt8, 6, 9, 4); gold[2:4, 3:6, 2:3] .= 1
    segm = zeros(UInt8, 6, 9, 4); segm[3:5, 5:8, 2:3] .= 1
    everything = scoreAll(identity, gold, segm)

    for (name, toBackend) in BACKENDS
        @testset "$name" begin
            g, s = toBackend(gold), toBackend(segm)

            # nothing requested: every field keeps -1.0
            conf = ConfigurtationStruct()
            res = calcMetricGlobal(prepareMetrics(conf), conf, g, s, 1)
            @test all(getfield(res, field) == -1.0 for field in fieldnames(ResultMetrics))

            # one metric requested: that field is set and the ten others keep -1.0
            for metric in (:dice, :jaccard, :gce, :vol, :randInd, :ic, :kc, :mi, :vi, :md)
                conf = ConfigurtationStruct(; metric => true)
                res = calcMetricGlobal(prepareMetrics(conf), conf, g, s, 1)
                @test getfield(res, metric) === getfield(everything, metric)
                @test all(getfield(res, field) == -1.0 for field in fieldnames(ResultMetrics) if field != metric)
            end

            # the Hausdorff distance and the slice-wise metrics are not computed by
            # calcMetricGlobal: the flags change nothing
            conf = ConfigurtationStruct(hd=true, sliceWiseMetrics=true, dice=true)
            res = calcMetricGlobal(prepareMetrics(conf), conf, g, s, 1)
            @test res.hd == -1.0
            @test res.dice === everything.dice

            # one prepared dictionary serves many calls, also with volumes of another size
            conf = ConfigurtationStruct(dice=true, md=true)
            prepared = prepareMetrics(conf)
            @test prepared isa AbstractDict
            firstRun = calcMetricGlobal(prepared, conf, g, s, 1)
            small = calcMetricGlobal(prepared, conf, toBackend(gold[1:5, 1:8, :]), toBackend(segm[1:5, 1:8, :]), 1)
            again = calcMetricGlobal(prepared, conf, g, s, 1)
            @test again.dice === firstRun.dice && again.md === firstRun.md
            @test small.dice ≈ refSetOverlap(gold[1:5, 1:8, :], segm[1:5, 1:8, :], 1).dice rtol = 1e-14

            @test res isa ResultMetrics
            @test all(getfield(everything, field) isa Float64 for field in fieldnames(ResultMetrics))
        end
    end
end

@testset "BitArray and Bool masks" begin
    # `arr .> 0` on the CPU is a BitArray
    gold = zeros(UInt8, 6, 9, 4); gold[2:4, 3:6, 2:3] .= 1
    segm = zeros(UInt8, 6, 9, 4); segm[3:5, 5:8, 2:3] .= 2
    expected = scoreAll(identity, gold, UInt8.(segm .== 2))
    fromBits = scoreAll(identity, gold .> 0, segm .> 0, true)
    fromBools = scoreAll(identity, Array(gold .> 0), Array(segm .> 0), true)
    mixed = scoreAll(identity, gold .> 0, Array(segm .> 0), true)
    for field in fieldnames(ResultMetrics)
        @test getfield(fromBits, field) === getfield(expected, field)
        @test getfield(fromBools, field) === getfield(expected, field)
        @test getfield(mixed, field) === getfield(expected, field)
    end
    @test fromBits.dice ≈ 16 / 48 rtol = 1e-14
end

@testset "Mahalanobis distance and voxel geometry" begin
    # The package works in voxel indices. The Mahalanobis distance does not change under an
    # invertible affine map of the coordinates, so the voxel-index value equals the value in
    # millimetres for any spacing, direction and origin. Checked against a reference that
    # works in physical coordinates.
    gold = zeros(UInt8, 12, 10, 7); gold[3:8, 2:7, 2:5] .= 1; gold[9:10, 8:9, 6] .= 1
    segm = zeros(UInt8, 12, 10, 7); segm[4:10, 3:9, 3:6] .= 1; segm[2, 2, 1:2] .= 1
    voxelValue = calculateMalahlinobisDistance(gold, segm, 1)
    @test voxelValue ≈ refMahalanobis(gold, segm, 1) rtol = 1e-11

    c, s = cosd(30), sind(30)
    geometries = [
        (spacing=(1.0, 1.0, 1.0), direction=Matrix(1.0I, 3, 3), origin=(0.0, 0.0, 0.0)),
        (spacing=(0.7, 0.7, 5.0), direction=Matrix(1.0I, 3, 3), origin=(0.0, 0.0, 0.0)),
        (spacing=(0.5, 2.0, 3.0), direction=Matrix(1.0I, 3, 3), origin=(-120.5, 33.0, 1012.25)),
        # axes flipped and permuted (an LPS to RAS style change)
        (spacing=(0.8, 0.8, 2.5), direction=[-1.0 0.0 0.0; 0.0 -1.0 0.0; 0.0 0.0 1.0], origin=(10.0, -4.0, 7.5)),
        (spacing=(0.8, 1.2, 2.5), direction=[0.0 0.0 1.0; 1.0 0.0 0.0; 0.0 1.0 0.0], origin=(0.0, 0.0, 0.0)),
        # gantry rotated by 30 degrees about z
        (spacing=(0.9, 0.9, 4.0), direction=[c -s 0.0; s c 0.0; 0.0 0.0 1.0], origin=(5.0, 6.0, 7.0)),
    ]
    for geometry in geometries
        @test voxelValue ≈ refMahalanobisPhysical(gold, segm, 1; geometry...) rtol = 1e-10
    end

    # the moments themselves are in voxel indices, first voxel at (1, 1, 1)
    twoVoxels = zeros(UInt8, 4, 5, 6); twoVoxels[2, 3, 4] = 1; twoVoxels[4, 3, 4] = 1
    moments = maskMoments(twoVoxels, 1)
    @test moments.count == 2
    @test moments.mean == [3.0, 3.0, 4.0]
    @test moments.scatter == [2.0 0.0 0.0; 0.0 0.0 0.0; 0.0 0.0 0.0]   # (2 - 3)^2 + (4 - 3)^2
    emptyMoments = maskMoments(zeros(UInt8, 4, 5, 6), 1)
    @test emptyMoments.count == 0 && all(isnan, emptyMoments.mean) && iszero(emptyMoments.scatter)
end
