@testset "metrics through calcMetricGlobal" begin
    allMetrics = ConfigurtationStruct(dice=true, jaccard=true, gce=true, vol=true, randInd=true,
        ic=true, kc=true, mi=true, vi=true, md=true)

    # example from the README
    goldReadme = ones(Float32, 3, 3, 3)
    segmReadme = ones(Float64, 3, 3, 3)
    segmReadme[1, 1, 1] = 0; segmReadme[3, 3, 3] = 0; segmReadme[3, 2, 3] = 0; segmReadme[3, 2, 2] = 0
    segmReadme = Float32.(segmReadme)   # Metal has no Float64 arrays

    Random.seed!(23)
    # 1.47 million voxels, true positives above 65535 so UInt32 products would wrap
    goldRand = rand(UInt8.(0:1), 128, 120, 96)
    segmRand = copy(goldRand)
    flip = rand(Float32, size(goldRand)) .< 0.2f0
    segmRand[flip] .= 0x01 .- segmRand[flip]
    ref = refCounts(goldRand, segmRand, 1)
    refArgs = Float64.((ref.tp, ref.fp, ref.fn, ref.tn))
    @test ref.tp > 65535

    results = Dict{String,Any}()
    for (name, toBackend) in BACKENDS
        @testset "$name" begin
            conf = ConfigurtationStruct(md=true, dice=true)
            res = calcMetricGlobal(prepareMetrics(conf), conf, toBackend(goldReadme), toBackend(segmReadme), UInt8(1))
            @test res.dice == 2 * 23 / (2 * 23 + 4)       # tp 23, fp 0, fn 4
            @test isapprox(res.md, 0.127; atol=5e-4)     # value stated in the README
            @test res.ic == -1.0 && res.hd == -1.0       # not requested

            res = calcMetricGlobal(prepareMetrics(allMetrics), allMetrics, toBackend(goldRand), toBackend(segmRand), 1)
            results[name] = res
            @test res.dice ≈ refDice(refArgs...) rtol = 1e-12
            @test res.jaccard ≈ refJaccard(refArgs...) rtol = 1e-12
            @test res.vol ≈ refVolume(refArgs...) rtol = 1e-12
            @test res.gce ≈ refGce(refArgs...) rtol = 1e-12
            @test res.randInd ≈ refAdjustedRand(refArgs...) rtol = 1e-9
            # the package rounds an intermediate of kappa, mutual information and variation of
            # information to Float32, so these three agree with Float64 references to about 1e-6
            @test res.kc ≈ refKappa(refArgs...) rtol = 1e-5
            @test res.mi ≈ refMutualInformation(refArgs...) rtol = 1e-5
            @test res.vi ≈ refVariationOfInformation(refArgs...) rtol = 1e-5
            @test res.ic ≈ refInterclassCorr(goldRand, segmRand, 1) rtol = 1e-10
            @test res.md ≈ refMahalanobis(goldRand, segmRand, 1) rtol = 1e-8

            # interclass correlation edge cases
            @test calculateInterclassCorr(toBackend(goldRand), toBackend(goldRand), 1) == 1.0
            @test isnan(calculateInterclassCorr(toBackend(goldReadme), toBackend(goldReadme), 1))
        end
    end

    # the device only counts integers, so every backend gives the same Float64 bit for bit
    for (name, res) in results
        for field in fieldnames(ResultMetrics)
            @test getfield(res, field) === getfield(results["CPU"], field)
        end
    end
end
