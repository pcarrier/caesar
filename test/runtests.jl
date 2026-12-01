using Caesar, LinearAlgebra, Random, Test

@testset "Choosing a continuation" begin
    scores = Float32[-2, 1, 1, -4]
    rng = Xoshiro(18)
    @test Caesar.sample_token(scores, 0, 0, 1, rng) == 1
    @test Set(Caesar.sample_token(scores, 1, 2, 1, rng) for _ in 1:100) == Set([1, 2])
    @test Caesar.sample_token(Float32[-9, 20, 5], 0.7, 0, 0.9, rng) == 1
end

@testset "A delta head reads its own write" begin
    # Use one key for each column of the table. The second step halves what
    # the first column remembers, writes to the second column, then reads both.
    q = reshape(Float32[1, 0, 1, 1], 2, 1, 2)
    k = reshape(Float32[1, 0, 0, 1], 2, 1, 2)
    v = reshape(Float32[2, 4, 6, 8], 2, 1, 2)
    decay, beta = Float32[1 0.5], Float32[0.5 0.25]
    s = zeros(Float32, 2, 2, 1)
    y = Caesar.delta_rule!(s, q, k, v, decay, beta)
    @test y[:, 1, :] == Float32[1 2; 2 3]
    @test s[:, :, 1] == Float32[0.5 1.5; 1 2]
    state = zeros(Float32, 2, 2, 1)
    for t in 1:2
        step = Caesar.delta_rule!(state, q[:, :, t:t], k[:, :, t:t], v[:, :, t:t], decay[:, t:t], beta[:, t:t])
        @test step[:, :, 1] == y[:, :, t]
    end
end

@testset "Coordinates and visual packing" begin
    r = Dict("rope_theta" => 10000, "partial_rotary_factor" => 0.75, "mrope_section" => [1, 1, 1])
    angles = Caesar.text_angles(Dict("head_dim" => 8, "rope_parameters" => r), reshape([1, 2, 3], 3, 1))
    @test vec(angles) ≈ Float32[1, 2 * 10000^(-1 / 3), 3 * 10000^(-2 / 3)]
    x = ones(Float32, 8, 1, 1)
    @test Caesar.rotate!(x, angles)[7:8, 1, 1] == [1, 1]
    frames = reshape(1:(2 * 4 * 2 * 2), 2, 4, 2, 2)
    p = Caesar.patches(frames, 1, 2)
    @test p[:, 1] == vec(permutedims(frames[:, 1, 1, :]))
    @test p[:, 3] == vec(permutedims(frames[:, 1, 2, :]))
    @test p[:, 5] == vec(permutedims(frames[:, 3, 1, :]))
end

@testset "Packed weights and projections" begin
    w = reshape(Float32.(sin.(1:128)), 64, 2)
    scales, codes = Caesar.pack_groups(w)
    packed = Caesar.Q4Matrix(scales, codes)
    restored = Matrix(packed)
    @test maximum(abs.(restored - w)) <= maximum(scales) / 2 + eps(Float16)
    @test sizeof(codes) + sizeof(scales) == 18 * 4
    x = reshape(Float32.(cos.(1:192)), 64, 3)
    for input in (x, x[:, 1:1])
        @test Caesar.project(packed, input) ≈ restored' * input atol = 2.0f-5
    end
    zero_scales, zero_codes = Caesar.pack_groups(zeros(Float32, 32, 1))
    @test all(iszero, Caesar.Q4Matrix(zero_scales, zero_codes))
end

if haskey(ENV, "CAESAR_TEST_MODEL")
    include("checkpoint.jl")
end
