@testset "confusion counts" begin
    # hand-built masks: 2 voxels true in both, 1 only in segm, 3 only in gold, 6 in neither
    goldHand = reshape(UInt8[1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], 2, 3, 2)
    segmHand = reshape(UInt8[1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0], 2, 3, 2)

    Random.seed!(11)
    goldRand = rand(UInt8.(0:3), 67, 45, 31)   # 93465 voxels, not a multiple of the chunk
    segmRand = rand(UInt8.(0:3), 67, 45, 31)

    for (name, toBackend) in BACKENDS
        @testset "$name" begin
            counts = confusionCounts(toBackend(goldHand), toBackend(segmHand), 1)
            @test counts == (tp=2, fp=1, fn=3, tn=6)

            for label in (0, 1, 3)
                @test confusionCounts(toBackend(goldRand), toBackend(segmRand), label) ==
                      refCounts(goldRand, segmRand, label)
            end

            # chunk sizes that do not divide the volume, one voxel per work item, one work item
            for chunk in (1, 7, 1000, 10^6)
                @test confusionCounts(toBackend(goldHand), toBackend(segmHand), 1; chunk=chunk) ==
                      (tp=2, fp=1, fn=3, tn=6)
                @test confusionCounts(toBackend(goldRand), toBackend(segmRand), 2; chunk=chunk) ==
                      refCounts(goldRand, segmRand, 2)
            end

            # element types; the label is converted on the host, a Float64 label never reaches the device
            for T in (Bool, Int32, UInt16, Float32)
                g = Array{T}(goldRand .== 1)
                s = Array{T}(segmRand .== 1)
                @test confusionCounts(toBackend(g), toBackend(s), 1.0) == refCounts(goldRand, segmRand, 1)
            end
            # gold and segmentation with different element types
            @test confusionCounts(toBackend(Float32.(goldRand)), toBackend(Int32.(segmRand)), UInt8(2)) ==
                  refCounts(goldRand, segmRand, 2)
        end
    end

    # BitArray masks on the CPU
    @test confusionCounts(goldRand .== 1, segmRand .== 1, true) == refCounts(goldRand, segmRand, 1)
    @test calculateMalahlinobisDistance(goldRand .== 1, segmRand .== 1, true) ==
          calculateMalahlinobisDistance(goldRand, segmRand, 1)

    @test_throws DimensionMismatch confusionCounts(goldHand, segmRand, 1)
    if length(BACKENDS) > 1
        # gold on the GPU and segmentation on the CPU
        @test_throws ArgumentError confusionCounts(BACKENDS[2][2](goldHand), segmHand, 1)
    end
end
