# Losses against references and hand-computed values, on every backend. LOSS_RTOL is defined in
# testLosses.jl.

@testset "losses: references and edge cases" begin
    @testset "Hausdorff distance transform loss against a brute force reference" begin
        Random.seed!(19)
        cases = [
            "2D, one channel" => (rand(Float32, 1, 9, 7, 2), Float32.(rand(Float32, 1, 9, 7, 2) .> 0.5f0)),
            "2D, three channels" => (rand(Float32, 3, 8, 6, 2), Float32.(rand(Float32, 3, 8, 6, 2) .> 0.6f0)),
            "3D, two channels" => (rand(Float32, 2, 5, 6, 4, 3), Float32.(rand(Float32, 2, 5, 6, 4, 3) .> 0.5f0)),
        ]
        for (caseName, (input, target)) in cases, (name, toBackend) in BACKENDS
            @testset "$caseName $name" begin
                x, y = toBackend(input), toBackend(target)
                for α in (1.0, 2.0), includeBackground in (true, false), batch in (false, true)
                    expected(reduction) = refHausdorffDT(input, target; α=α, includeBackground=includeBackground,
                        reduction=reduction, batch=batch)
                    actual(reduction) = hausdorffdt_loss(x, y; α=α, include_background=includeBackground,
                        reduction=reduction, batch=batch)
                    @test actual(:mean) ≈ expected(:mean) rtol = LOSS_RTOL
                    @test actual(:sum) ≈ expected(:sum) rtol = LOSS_RTOL
                    perItem = Array(actual(:none))
                    reference = expected(:none)
                    # (N, C, 1, 1) for 2D inputs and (N, C, 1, 1, 1) for 3D inputs
                    @test size(perItem) == (size(reference)..., ntuple(_ -> 1, ndims(input) - 2)...)
                    @test vec(perItem) ≈ vec(reference) rtol = LOSS_RTOL
                end
                # the inputs are not modified, also with sigmoid=true
                hausdorffdt_loss(x, y; sigmoid=true)
                @test Array(x) == input && Array(y) == target
            end
        end
        @test_throws ErrorException hausdorffdt_loss(zeros(Float32, 1, 2, 2, 1), zeros(Float32, 1, 2, 2, 1); reduction=:median)
        @test_throws AssertionError hausdorffdt_loss(zeros(Float32, 2, 2, 2), zeros(Float32, 2, 2, 2))
        @test_throws AssertionError hausdorffdt_loss(zeros(Float32, 1, 2, 2, 1), zeros(Float32, 1, 2, 3, 1))
    end

    @testset "Hausdorff distance transform loss, hand-computed" begin
        # one channel, one row of five pixels, batch of 1
        # target mask 1 1 0 0 0: distance to the border from inside 2 1 0 0 0, from outside 0 0 1 2 3
        # prediction mask 1 1 1 0 0: from inside 3 2 1 0 0, from outside 0 0 0 1 2
        prediction = reshape(Float32[1, 1, 1, 0, 0], 1, 5, 1, 1)
        target = reshape(Float32[1, 1, 0, 0, 0], 1, 5, 1, 1)
        for (name, toBackend) in BACKENDS
            x, y = toBackend(prediction), toBackend(target)
            # the masks differ in pixel 3 only: (1 - 0)^2 * (1^α + 1^α) / 5
            @test hausdorffdt_loss(x, y; α=2.0) ≈ 2 / 5 rtol = LOSS_RTOL
            @test hausdorffdt_loss(x, y; α=1.0) ≈ 2 / 5 rtol = LOSS_RTOL
            # soft prediction 0.9 0.8 0.7 0.2 0.1 has the same mask; squared errors
            # 0.01 0.04 0.49 0.04 0.01 times the fields (3 + 2), (2 + 1), (1 + 1), (1 + 2), (2 + 3)
            soft = toBackend(reshape(Float32[0.9, 0.8, 0.7, 0.2, 0.1], 1, 5, 1, 1))
            @test hausdorffdt_loss(soft, y; α=1.0) ≈ (0.05 + 0.12 + 0.98 + 0.12 + 0.05) / 5 rtol = LOSS_RTOL
            # α = 2: the fields become 9 + 4, 4 + 1, 1 + 1, 1 + 4, 4 + 9
            @test hausdorffdt_loss(soft, y; α=2.0) ≈ (0.13 + 0.20 + 0.98 + 0.20 + 0.13) / 5 rtol = LOSS_RTOL
            # equal inputs
            @test hausdorffdt_loss(y, y) == 0
            # a mask that is all true or all false has no border: its distance field is 0
            blank = toBackend(zeros(Float32, 1, 5, 1, 1))
            filled = toBackend(ones(Float32, 1, 5, 1, 1))
            @test hausdorffdt_loss(blank, filled) == 0
        end
    end

    @testset "perfect, empty and opposite predictions" begin
        Random.seed!(29)
        target = Float32.(rand(Float32, 2, 6, 5, 4, 2) .> 0.5f0)
        n = length(target)
        ones_ = count(==(1.0f0), target)
        # cross entropy clamps predictions to [epsilon, 1 - epsilon] in Float32. Float32 has
        # 1 - 1f-5 == 0.99998999, so the two bounds give slightly different logarithms:
        # -log(lo) = 11.51293 for a missed element and -log(1 - hi) = 11.51157 for a false alarm
        lo, hi = Float64(1.0f-5), Float64(1.0f0 - 1.0f-5)
        for (name, toBackend) in BACKENDS
            @testset "$name" begin
                y = toBackend(target)
                # the prediction equals the target (probabilities, no logistic function)
                @test dice_loss(y, y; sigmoid=false) ≈ 0 atol = 1e-6
                @test jaccard_loss(y, y; sigmoid=false) ≈ 0 atol = 1e-6
                # every element is predicted with probability hi after the clamp
                @test cross_entropy_loss(y, y; sigmoid=false) ≈ -log(hi) rtol = LOSS_RTOL

                # prediction and target both empty: (0 + epsilon) / (0 + epsilon)
                blank = toBackend(zeros(Float32, size(target)))
                @test dice_loss(blank, blank; sigmoid=false) == 0
                @test jaccard_loss(blank, blank; sigmoid=false) == 0
                # with epsilon = 0 the same pair is 0 / 0
                @test isnan(dice_loss(blank, blank; sigmoid=false, epsilon=0))
                @test isnan(jaccard_loss(blank, blank; sigmoid=false, epsilon=0))

                # empty prediction, non-empty target: 1 - epsilon / (sum(target) + epsilon)
                @test dice_loss(blank, y; sigmoid=false) ≈ 1 - 1e-5 / (ones_ + 1e-5) rtol = 1e-12
                @test jaccard_loss(blank, y; sigmoid=false) ≈ 1 - 1e-5 / (ones_ + 1e-5) rtol = 1e-12
                # the elements of the target are predicted with probability lo after the clamp
                @test cross_entropy_loss(blank, y; sigmoid=false) ≈
                      (ones_ * -log(lo) + (n - ones_) * -log(hi)) / n rtol = LOSS_RTOL

                # the opposite mask: no overlap, the union is the whole array
                opposite = toBackend(1.0f0 .- target)
                @test dice_loss(opposite, y; sigmoid=false, epsilon=0) == 1
                @test jaccard_loss(opposite, y; sigmoid=false, epsilon=0) == 1
                @test cross_entropy_loss(opposite, y; sigmoid=false) ≈
                      (ones_ * -log(lo) + (n - ones_) * -log(1 - hi)) / n rtol = LOSS_RTOL

                # logits of 0 are probabilities of 0.5: sum(p .* t) = ones / 2, sum(p) = n / 2
                logits = toBackend(zeros(Float32, size(target)))
                @test dice_loss(logits, y; epsilon=0) ≈ 1 - ones_ / (n / 2 + ones_) rtol = LOSS_RTOL
                @test jaccard_loss(logits, y; epsilon=0) ≈ 1 - (ones_ / 2) / (n / 2 + ones_ - ones_ / 2) rtol = LOSS_RTOL
                @test cross_entropy_loss(logits, y) ≈ log(2) rtol = LOSS_RTOL
            end
        end
    end

    @testset "argument checks" begin
        a4 = zeros(Float32, 1, 2, 2, 1)
        for loss in (dice_loss, jaccard_loss, cross_entropy_loss)
            @test_throws AssertionError loss(zeros(Float32, 2, 2, 2), zeros(Float32, 2, 2, 2))      # 3D
            @test_throws AssertionError loss(a4, zeros(Float32, 1, 2, 3, 1))                        # sizes differ
            @test_throws MethodError loss(zeros(Float64, 1, 2, 2, 1), zeros(Float64, 1, 2, 2, 1))   # Float32 only
        end
        @test_throws MethodError hausdorffdt_loss(zeros(Float64, 1, 2, 2, 1), zeros(Float64, 1, 2, 2, 1))
    end

    @testset "distance transform, hand-computed and degenerate" begin
        # distance to the single false corner of a 2 x 2 x 2 block
        block = trues(2, 2, 2); block[1, 1, 1] = false
        expected = [sqrt((i - 1)^2 + (j - 1)^2 + (k - 1)^2) for i in 1:2, j in 1:2, k in 1:2]
        @test distance_transform_edt(block) ≈ expected atol = 1e-14
        # the nearest false element can be diagonal: 3 x 3 with false corners
        square = trues(3, 3); square[1, 1] = square[1, 3] = square[3, 1] = square[3, 3] = false
        @test distance_transform_edt(square) ≈ [0 1 0; 1 sqrt(2) 1; 0 1 0] atol = 1e-14
        @test distance_transform_edt(falses(3, 4)) == zeros(3, 4)
        # no false element to measure to
        @test all(isinf, distance_transform_edt(trues(3, 4)))
        @test distance_transform_edt(Bool[]) == Float64[]
        # Array{Bool} and BitArray give the same result
        mask = Bool[1 1 0; 1 1 1; 1 1 1]
        @test distance_transform_edt(mask) == distance_transform_edt(BitArray(mask))
        @test distance_transform_edt(mask) ≈ refDistanceTransform(mask) atol = 1e-14
        # long thin shapes and a 4D array
        Random.seed!(31)
        for dims in ((1, 17), (17, 1), (1, 1, 9), (3, 2, 4, 3))
            thin = rand(Bool, dims...); thin[end] = false
            @test distance_transform_edt(thin) ≈ refDistanceTransform(thin) atol = 1e-12
        end
    end
end
