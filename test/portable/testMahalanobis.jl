@testset "Mahalanobis distance" begin
    # the boxes of test/distanceMetr/MeansMahalinobisTest.jl in a volume half the size
    nx, ny, nz = 256, 256, 160
    gold = zeros(Float32, nx, ny, nz)
    segm = zeros(Float32, nx, ny, nz)
    gold[CartesianIndices((8, 15, 5)) .+ CartesianIndex(5, 5, 5)] .= 1
    gold[CartesianIndices((14, 19, 25)) .+ CartesianIndex(50, 49, 44)] .= 1
    gold[CartesianIndices((41, 43, 42)) .+ CartesianIndex(50, 49, 105)] .= 1
    segm[CartesianIndices((34, 117, 38)) .+ CartesianIndex(50, 50, 50)] .= 1
    reference = refMahalanobis(gold, segm, 1)

    distances = Float64[]
    for (name, toBackend) in BACKENDS
        @testset "$name" begin
            g, s = toBackend(gold), toBackend(segm)
            md = calculateMalahlinobisDistance(g, s, 1)
            push!(distances, md)
            @test md ≈ reference rtol = 1e-9

            moments = maskMoments(g, 1)
            points = [Float64(I[d]) for I in findall(==(1), gold), d in 1:3]
            @test moments.count == size(points, 1)
            @test moments.mean ≈ vec(sum(points; dims=1)) ./ size(points, 1) rtol = 1e-12
            centered = points .- moments.mean'
            @test moments.scatter ≈ centered' * centered rtol = 1e-9

            @test calculateMalahlinobisDistance(g, g, 1) == 0.0
            @test isnan(calculateMalahlinobisDistance(g, toBackend(zeros(Float32, nx, ny, nz)), 1))
            # both masks inside one plane: the pooled covariance is singular
            flat = zeros(Float32, 16, 16, 16); flat[2:9, 3:7, 4] .= 1
            flat2 = zeros(Float32, 16, 16, 16); flat2[5:12, 6:11, 4] .= 1
            @test isnan(calculateMalahlinobisDistance(toBackend(flat), toBackend(flat2), 1))
        end
    end
    @test all(d -> d === distances[1], distances)
    @test_throws DimensionMismatch calculateMalahlinobisDistance(gold, zeros(Float32, 4, 4, 4), 1)
end
