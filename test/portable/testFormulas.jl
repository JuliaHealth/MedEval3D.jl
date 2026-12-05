# The functions that turn the four confusion counts into a metric. They run on the host, so
# there is no backend loop here.
using MedEval3D: MainOverlap, RandIndex, ProbabilisticMetrics, VolumeMetric, InformationTheorhetic

# package function and the positions of its arguments in (tp, fp, fn, tn)
const COUNT_FORMULAS = (
    dice=(MainOverlap.dice, (1, 2, 3)),
    jaccard=(MainOverlap.jaccard, (1, 2, 3)),
    vol=(VolumeMetric.getVolumMetric, (1, 2, 3)),
    gce=(MainOverlap.gce, (4, 1, 2, 3)),
    randInd=(RandIndex.calculateAdjustedRandIndex, (4, 1, 2, 3)),
    kc=(ProbabilisticMetrics.calculateCohenCappa, (4, 1, 2, 3)),
    mi=(InformationTheorhetic.mutualInformationMetr, (4, 1, 2, 3)),
    vi=(InformationTheorhetic.variationOfInformation, (4, 1, 2, 3)),
)
callFormula(name, counts) = (entry = COUNT_FORMULAS[name]; entry[1]((counts[i] for i in entry[2])...))

const EXACT_FORMULAS = (dice=exactDice, jaccard=exactJaccard, vol=exactVolume, gce=exactGce,
    randInd=exactAdjustedRand, kc=exactKappa)

@testset "formulas on the confusion counts" begin
    @testset "hand-computed table" begin
        # tp = 2, fp = 1, fn = 3, tn = 6, n = 12: the masks of the "confusion counts" testset
        tp, fp, fn, tn = 2, 1, 3, 6
        @test MainOverlap.dice(tp, fp, fn) == 0.5                     # 4 / 8
        @test MainOverlap.jaccard(tp, fp, fn) ≈ 1 / 3 rtol = 1e-15    # 2 / 6
        @test VolumeMetric.getVolumMetric(tp, fp, fn) == 0.75         # 1 - 2 / 8
        # e1 = (3 * 7 / 5 + 1 * 13 / 7) / 12 = 53 / 105, e2 = (1 * 5 / 3 + 3 * 15 / 9) / 12 = 5 / 9
        @test MainOverlap.gce(tn, tp, fp, fn) ≈ 53 / 105 rtol = 1e-15
        # pairs inside the cells 1 + 0 + 3 + 15 = 19, gold margins 10 + 21 = 31, segmentation
        # margins 3 + 36 = 39, all pairs 66: (19 - 31 * 39 / 66) / (35 - 31 * 39 / 66) = 15 / 367
        @test RandIndex.calculateAdjustedRandIndex(tn, tp, fp, fn) ≈ 15 / 367 rtol = 1e-13
        # agreement 8, chance (9 * 7 + 3 * 5) / 12 = 6.5: (8 - 6.5) / (12 - 6.5) = 3 / 11
        @test ProbabilisticMetrics.calculateCohenCappa(tn, tp, fp, fn) ≈ 3 / 11 rtol = 1e-15
        # entropies in bits of the margins (5/12, 7/12) and (3/12, 9/12) and of the four cells
        h(ps...) = -sum(p * log2(p) for p in ps)
        hGold, hSegm, hJoint = h(5 / 12, 7 / 12), h(3 / 12, 9 / 12), h(2 / 12, 1 / 12, 3 / 12, 6 / 12)
        @test InformationTheorhetic.mutualInformationMetr(tn, tp, fp, fn) ≈ hGold + hSegm - hJoint atol = 1e-14
        @test InformationTheorhetic.variationOfInformation(tn, tp, fp, fn) ≈ 2 * hJoint - hGold - hSegm atol = 1e-14
        # grand mean 1/3, ssw = 1/6, ssb = 10/33: (10/33 - 1/6) / (10/33 + 1/6) = 9 / 31
        @test interclassCorrFromCounts(tp, fp, fn, tn) ≈ 9 / 31 rtol = 1e-14
    end

    @testset "random tables against exact rational arithmetic" begin
        Random.seed!(41)
        for _ in 1:200
            counts = Tuple(rand(1:10^rand(1:7), 4))       # (tp, fp, fn, tn), every count at least 1
            for (name, exact) in pairs(EXACT_FORMULAS)
                @test callFormula(name, counts) ≈ Float64(exact(counts...)) rtol = 1e-11 atol = 1e-13
            end
            @test interclassCorrFromCounts(counts...) ≈ Float64(exactInterclassCorr(counts...)) rtol = 1e-9 atol = 1e-13
            # BigFloat references for the two entropy based metrics
            bigCounts = BigFloat.(counts)
            @test callFormula(:mi, counts) ≈ Float64(refMutualInformation(bigCounts...)) atol = 1e-13
            @test callFormula(:vi, counts) ≈ Float64(refVariationOfInformation(bigCounts...)) atol = 1e-13
        end
    end

    @testset "integer counts of any width" begin
        # tp, fp and fn above 65535 with fp > fn. UInt32 products and differences of these wrap.
        counts = (70_000, 90_000, 80_000, 1_000_000)     # tp, fp, fn, tn
        asTypes(types...) = Tuple(T(c) for (T, c) in zip(types, counts))
        inputs = [
            "Int64" => asTypes(Int64, Int64, Int64, Int64),
            "UInt32" => asTypes(UInt32, UInt32, UInt32, UInt32),
            # what TpfpfnKernel.getMetricsCPU of the CUDA extension passes: UInt32 counts read
            # from the device and an Int64 tn computed from the number of voxels
            "UInt32 with Int64 tn" => asTypes(UInt32, UInt32, UInt32, Int64),
            "Int32" => asTypes(Int32, Int32, Int32, Int32),
            "UInt64" => asTypes(UInt64, UInt64, UInt64, UInt64),
        ]
        for (typeName, typed) in inputs
            @testset "$typeName" begin
                for (name, exact) in pairs(EXACT_FORMULAS)
                    @test callFormula(name, typed) ≈ Float64(exact(counts...)) rtol = 1e-12
                end
                @test callFormula(:mi, typed) ≈ Float64(refMutualInformation(BigFloat.(counts)...)) rtol = 1e-12
                @test callFormula(:vi, typed) ≈ Float64(refVariationOfInformation(BigFloat.(counts)...)) rtol = 1e-12
                @test interclassCorrFromCounts(typed...) ≈ Float64(exactInterclassCorr(counts...)) rtol = 1e-12
            end
        end
    end

    @testset "tables with an empty cell" begin
        n = 1000
        # identical masks, 100 voxels set: tp = 100, tn = 900
        @test MainOverlap.dice(100, 0, 0) == 1.0
        @test MainOverlap.jaccard(100, 0, 0) == 1.0
        @test VolumeMetric.getVolumMetric(100, 0, 0) == 1.0
        @test MainOverlap.gce(900, 100, 0, 0) == 0.0
        @test RandIndex.calculateAdjustedRandIndex(900, 100, 0, 0) == 1.0
        @test ProbabilisticMetrics.calculateCohenCappa(900, 100, 0, 0) == 1.0
        # the mutual information of a mask with itself is its entropy
        @test InformationTheorhetic.mutualInformationMetr(900, 100, 0, 0) ≈ -(0.1 * log2(0.1) + 0.9 * log2(0.9)) rtol = 1e-14
        @test InformationTheorhetic.variationOfInformation(900, 100, 0, 0) == 0.0
        @test interclassCorrFromCounts(100, 0, 0, 900) == 1.0

        # disjoint masks: tp = 0. Dice and Jaccard are 0, the volumes 100 and 300 give 1 - 200 / 400
        @test MainOverlap.dice(0, 300, 100) == 0.0
        @test MainOverlap.jaccard(0, 300, 100) == 0.0
        @test VolumeMetric.getVolumMetric(0, 300, 100) == 0.5
        @test ProbabilisticMetrics.calculateCohenCappa(600, 0, 300, 100) ≈ Float64(exactKappa(0, 300, 100, 600)) rtol = 1e-14
        @test ProbabilisticMetrics.calculateCohenCappa(600, 0, 300, 100) < 0

        # one mask is the complement of the other: tp = tn = 0. Every voxel disagrees, yet each
        # mask determines the other, so the two partitions are the same
        @test ProbabilisticMetrics.calculateCohenCappa(0, 0, 500, 500) == -1.0
        @test RandIndex.calculateAdjustedRandIndex(0, 0, 500, 500) ≈ 1.0 rtol = 1e-12
        @test InformationTheorhetic.mutualInformationMetr(0, 0, 500, 500) == 1.0     # one bit
        @test InformationTheorhetic.variationOfInformation(0, 0, 500, 500) == 0.0
        @test interclassCorrFromCounts(0, 500, 500, 0) ≈ -1.0 rtol = 1e-12
        @test MainOverlap.gce(0, 0, 500, 500) == 1.0

        # the segmentation is empty and the gold standard has 250 voxels: fn = 250, tn = 750.
        # A constant mask has entropy 0 and shares no information, and the variation of
        # information is the entropy of the gold standard, H(1/4) = 0.811278 bits
        @test MainOverlap.dice(0, 0, 250) == 0.0
        @test VolumeMetric.getVolumMetric(0, 0, 250) == 0.0
        @test ProbabilisticMetrics.calculateCohenCappa(750, 0, 0, 250) == 0.0
        @test RandIndex.calculateAdjustedRandIndex(750, 0, 0, 250) == 0.0
        @test InformationTheorhetic.mutualInformationMetr(750, 0, 0, 250) == 0.0
        @test InformationTheorhetic.variationOfInformation(750, 0, 0, 250) ≈ -(0.25 * log2(0.25) + 0.75 * log2(0.75)) rtol = 1e-14
        # the same with the roles swapped (empty gold standard, fp = 250)
        @test InformationTheorhetic.mutualInformationMetr(750, 0, 250, 0) == 0.0
        @test InformationTheorhetic.variationOfInformation(750, 0, 250, 0) ≈ -(0.25 * log2(0.25) + 0.75 * log2(0.75)) rtol = 1e-14

        # no true negatives: the gold standard fills the volume and the segmentation half of it
        @test InformationTheorhetic.mutualInformationMetr(0, 500, 0, 500) == 0.0
        @test InformationTheorhetic.variationOfInformation(0, 500, 0, 500) == 1.0    # H(1/2)
    end

    @testset "values the formulas leave undefined" begin
        # Both masks empty (only true negatives): every ratio below is 0 / 0. The package
        # returns NaN, except the adjusted Rand index, which returns 0.0.
        @test isnan(MainOverlap.dice(0, 0, 0))
        @test isnan(MainOverlap.jaccard(0, 0, 0))
        @test isnan(VolumeMetric.getVolumMetric(0, 0, 0))
        @test isnan(ProbabilisticMetrics.calculateCohenCappa(1000, 0, 0, 0))
        @test isnan(interclassCorrFromCounts(0, 0, 0, 1000))
        @test RandIndex.calculateAdjustedRandIndex(1000, 0, 0, 0) == 0.0
        @test InformationTheorhetic.mutualInformationMetr(1000, 0, 0, 0) == 0.0
        @test InformationTheorhetic.variationOfInformation(1000, 0, 0, 0) == 0.0
        # both masks fill the volume (only true positives)
        @test isnan(ProbabilisticMetrics.calculateCohenCappa(0, 1000, 0, 0))
        @test RandIndex.calculateAdjustedRandIndex(0, 1000, 0, 0) == 0.0
        # the global consistency error divides by tp + fn, tn + fp, tp + fp and tn + fn: it is
        # NaN as soon as one mask is empty or fills the volume
        @test isnan(MainOverlap.gce(1000, 0, 0, 0))
        @test isnan(MainOverlap.gce(750, 0, 0, 250))
        @test isnan(MainOverlap.gce(750, 0, 250, 0))
        @test isnan(MainOverlap.gce(0, 500, 0, 500))
    end

    @testset "symmetry" begin
        # swapping the gold standard and the segmentation swaps fp and fn
        Random.seed!(43)
        for _ in 1:50
            tp, fp, fn, tn = rand(1:10^5, 4)
            for name in keys(COUNT_FORMULAS)
                @test callFormula(name, (tp, fp, fn, tn)) ≈ callFormula(name, (tp, fn, fp, tn)) rtol = 1e-12 atol = 1e-14
            end
            @test interclassCorrFromCounts(tp, fp, fn, tn) ≈ interclassCorrFromCounts(tp, fn, fp, tn) rtol = 1e-12
        end
    end

    @testset "counts given as a vector" begin
        # [tn, tp, fp, fn] = [6, 2, 1, 3], the hand-computed table above
        counts = [6.0, 2.0, 1.0, 3.0]
        blank = ResultMetrics()
        res = MainOverlap.calculateBAsicOverlap(counts, blank)
        @test res.dice == 0.5
        @test res.jaccard ≈ 1 / 3 rtol = 1e-15
        @test res.gce ≈ 53 / 105 rtol = 1e-15
        @test res.vol == -1.0
        res = VolumeMetric.calculateVolumeMetric(counts, res)
        @test res.vol == 0.75
        @test res.dice == 0.5
        # the argument is not modified
        @test blank.dice == -1.0 && blank.vol == -1.0
    end
end
