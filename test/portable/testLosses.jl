# Float32 partial sums are added in a different order on each backend, and exp/log differ in the
# last bit between the CPU and the GPU. Measured CPU vs Metal differences are below 1e-6 relative.
const LOSS_RTOL = 1e-5

@testset "losses" begin
    @testset "distance transform" begin
        Random.seed!(5)
        for dims in ((9,), (7, 11), (6, 5, 8))
            mask = rand(Bool, dims...)
            mask[1] = false   # at least one false element
            @test distance_transform_edt(mask) ≈ refDistanceTransform(mask) atol = 1e-12
        end
        row = Bool[0, 1, 1, 1, 1, 0]
        @test distance_transform_edt(row) == [0.0, 1.0, 2.0, 2.0, 1.0, 0.0]
    end

    Random.seed!(7)
    epsilon = 1e-5
    # layout (C, H, W, N) and (C, D, H, W, N)
    cases = [
        "2D" => (randn(Float32, 1, 32, 32, 2), Float32.(rand(Float32, 1, 32, 32, 2) .> 0.5f0)),
        "3D" => (randn(Float32, 2, 12, 14, 16, 3), Float32.(rand(Float32, 2, 12, 14, 16, 3) .> 0.5f0)),
    ]

    for (caseName, (input, target)) in cases
        p = refSigmoid.(Float64.(input))
        t = Float64.(target)
        refDiceLoss = 1 - (2 * sum(p .* t) + epsilon) / (sum(p) + sum(t) + epsilon)
        refJaccardLoss = 1 - (sum(p .* t) + epsilon) / (sum(p .+ t .- p .* t) + epsilon)
        pc = clamp.(p, epsilon, 1 - epsilon)
        refCrossEntropy = sum(@. -t * log(pc) - (1 - t) * log(1 - pc)) / length(t)

        cpu = Dict{Any,Any}()
        for (name, toBackend) in BACKENDS
            @testset "$caseName $name" begin
                x, y = toBackend(input), toBackend(target)
                @test dice_loss(x, y) ≈ refDiceLoss rtol = LOSS_RTOL
                @test jaccard_loss(x, y) ≈ refJaccardLoss rtol = LOSS_RTOL
                @test cross_entropy_loss(x, y) ≈ refCrossEntropy rtol = LOSS_RTOL
                # sigmoid=true works on a copy
                @test Array(x) == input

                # without the logistic function, on probabilities
                probs = toBackend(Float32.(p))
                @test dice_loss(probs, y; sigmoid=false) ≈ refDiceLoss rtol = LOSS_RTOL

                for reduction in (:mean, :sum, :none), includeBackground in (true, false)
                    loss = hausdorffdt_loss(x, y; sigmoid=true, reduction=reduction, include_background=includeBackground)
                    value = reduction == :none ? Array(loss) : loss
                    key = (reduction, includeBackground)
                    if name == "CPU"
                        cpu[key] = value
                        @test all(isfinite, value)
                    else
                        @test value ≈ cpu[key] rtol = LOSS_RTOL
                    end
                end
            end
        end
    end

    @testset "known answers" begin
        # one channel, 2x2 image, batch of 1; probabilities, no logistic function
        input = reshape(Float32[0.9, 0.2, 0.6, 0.1], 1, 2, 2, 1)
        target = reshape(Float32[1, 0, 1, 0], 1, 2, 2, 1)
        for (name, toBackend) in BACKENDS
            x, y = toBackend(input), toBackend(target)
            # intersection 1.5, sum(input) 1.8, sum(target) 2
            @test dice_loss(x, y; sigmoid=false, epsilon=0) ≈ 1 - 3.0 / 3.8 rtol = LOSS_RTOL
            # union 1.8 + 2 - 1.5
            @test jaccard_loss(x, y; sigmoid=false, epsilon=0) ≈ 1 - 1.5 / 2.3 rtol = LOSS_RTOL
            @test cross_entropy_loss(x, y; sigmoid=false) ≈
                  -(log(0.9) + log(0.8) + log(0.6) + log(0.9)) / 4 rtol = LOSS_RTOL
            # prediction mask [1 1; 0 0] and target mask [1 1; 0 0] (column major): every distance
            # field entry is 1, so the loss is mean((input - target)^2 * (1 + 1))
            @test hausdorffdt_loss(x, y; α=2.0) ≈ 2 * (0.1^2 + 0.2^2 + 0.4^2 + 0.1^2) / 4 rtol = LOSS_RTOL
        end
    end

    @test_throws AssertionError dice_loss(zeros(Float32, 2, 2, 2), zeros(Float32, 2, 2, 2))
end
