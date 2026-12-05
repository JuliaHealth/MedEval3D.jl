# Host-side helpers: the bit operations the Hausdorff kernel is built on and the
# KernelAbstractions helpers. No device involved.
using MedEval3D.BitWiseUtils
using MedEval3D.KAUtils

# reference: bits as a Vector{Bool}, position 1 is the least significant bit
toBits(x::UInt32) = [(x >> (pos - 1)) & 0x1 == 0x1 for pos in 1:32]
fromBits(bits) = reduce(|, (UInt32(1) << (pos - 1) for pos in 1:32 if bits[pos]); init=UInt32(0))
function refDilate(x::UInt32)
    bits = toBits(x)
    return fromBits([bits[pos] || (pos > 1 && bits[pos-1]) || (pos < 32 && bits[pos+1]) for pos in 1:32])
end

@testset "bit operations" begin
    Random.seed!(3)
    samples = vcat(UInt32[0, 1, 2, 0x80000000, 0x80000001, 0xffffffff, 0x00010000, 0x55555555], rand(UInt32, 50))

    @testset "isBit1AtPos" begin
        for x in samples
            @test [isBit1AtPos(x, pos) for pos in 1:32] == toBits(x)
        end
        @test isBit1AtPos(UInt8(1), 1) && !isBit1AtPos(UInt8(1), 2)
    end

    @testset "setting bits" begin
        for pos in 1:32
            numb = UInt32(0)
            @setBitTo1UINt32(numb, pos)
            @test numb isa UInt32
            @test toBits(numb) == [p == pos for p in 1:32]
            # setting a bit twice changes nothing
            @setBitTo1UINt32(numb, pos)
            @test count(toBits(numb)) == 1
        end
        numb = UInt32(0)
        @setBitTo1(numb, 2)
        @test isBit1AtPos(numb, 2) && !isBit1AtPos(numb, 1) && !isBit1AtPos(numb, 3)
        numb = UInt32(0)
        @setBitTo(numb, 5, true)
        @test numb == 16
        @setBitTo(numb, 2, true)
        @test numb == 18
        @setBitTo(numb, 5, false)
        @test numb == 2
        # an element of an array as the target
        numbs = [2]
        @setBitTo(numbs[1], 1, true)
        @test numbs == [3]
    end

    @testset "dilatation" begin
        for x in samples
            @test bitDilatate(x, UInt32(0)) == refDilate(x)
            @test bitDilatateUINt(x) == refDilate(x)
        end
        # the example of the docstring: bits 1 and 5 set give bits 1 2 4 5 6
        @test bitDilatate(UInt32(0b10001), UInt32(0)) == UInt32(0b111011)
        # the macro form, for results that leave bit 32 clear
        for x in samples
            isBit1AtPos(refDilate(x), 32) && continue
            @test @bitDilatate(x) === refDilate(x)
        end
    end

    @testset "passing ones" begin
        for source in samples, target in samples[1:8]
            @test llvmPassOnes(source, target) === source | target
            isBit1AtPos(source | target, 32) && continue
            @test @bitPassOnes(source, target) === source | target
        end
    end
end

@testset "KernelAbstractions helpers" begin
    @test DEFAULT_CHUNK == 1024
    @testset "chunkLayout" begin
        @test chunkLayout(1) == (1024, 1)
        @test chunkLayout(1024) == (1024, 1)
        @test chunkLayout(1025) == (1024, 2)
        @test chunkLayout(10, 3) == (3, 4)
        @test chunkLayout(9, 3) == (3, 3)
        @test chunkLayout(5, 100) == (100, 1)
        # no elements still gives one work item, and a chunk below 1 becomes 1
        @test chunkLayout(0) == (1024, 1)
        @test chunkLayout(10, 0) == (1, 10)
        @test chunkLayout(10, -4) == (1, 10)
        # the work items cover every element exactly once
        for n in (1, 7, 1000, 4097), chunk in (1, 2, 64, 5000)
            c, groups = chunkLayout(n, chunk)
            @test (groups - 1) * c < n <= groups * c
        end
    end

    @testset "matchLabel" begin
        @test matchLabel(zeros(UInt8, 2), 1.0) === 0x01
        @test matchLabel(zeros(Float32, 2), 1) === 1.0f0
        @test matchLabel(zeros(Float32, 2), UInt8(3)) === 3.0f0
        @test matchLabel(zeros(Bool, 2), 1) === true
        @test matchLabel(falses(2), 0) === false
        @test matchLabel(zeros(Int16, 2), -5) === Int16(-5)
        @test_throws InexactError matchLabel(zeros(UInt8, 2), 256)
        @test_throws InexactError matchLabel(zeros(UInt8, 2), -1)
        @test_throws InexactError matchLabel(zeros(Int32, 2), 0.5)
        @test_throws InexactError matchLabel(zeros(Bool, 2), 2)
    end

    @testset "denseArray and commonBackend" begin
        bits = BitArray([true false; false true])
        dense = denseArray(bits)
        @test dense isa Array{Bool,2} && dense == bits
        plain = zeros(Float32, 2, 2)
        @test denseArray(plain) === plain
        @test commonBackend(plain, zeros(UInt8, 3)) == KernelAbstractions.get_backend(plain)
        for (name, toBackend) in BACKENDS
            device = toBackend(plain)
            @test commonBackend(device, toBackend(zeros(Float32, 3))) == KernelAbstractions.get_backend(device)
            name == "CPU" || @test_throws ArgumentError commonBackend(device, plain)
        end
    end

    @testset "confusionCounts on arrays without voxels" begin
        @test confusionCounts(zeros(UInt8, 0, 3, 3), zeros(UInt8, 0, 3, 3), 1) == (tp=0, fp=0, fn=0, tn=0)
    end
end
