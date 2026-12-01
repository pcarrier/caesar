using JSON

# Float32 probes from Transformers 5.6.0 with the repository's pinned checkpoint.
# Compare rankings as well as scores to catch changes in embedding, mixing or cache layout.
@testset "Qwen3.5-2B checkpoint" begin
    m = load_model(ENV["CAESAR_TEST_MODEL"])
    t = Tokenizer(m)
    ref = JSON.parsefile(joinpath(@__DIR__, "reference.json"))
    prompt = prepare_prompt(m, t, "What is 2+2? Reply with one digit.")
    @test prompt.ids == ref["prompt_ids"]
    @test encode(t, "café 中文 👩🏼‍💻") == [895, 56868, 220, 99986, 59720, 102, 9008, 237, 120, 373, 235, 88995, 119]
    @test decode(t, encode(t, "<think>café 中文<|im_end|>")) == "<think>café 中文"
    @test decode(t, prepare_prompt(m, t, "  Hi  "; thinking = true).ids; skip_special = false) ==
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n"
    @test prepare_prompt(m, t, "  Hi  "; chat = false).ids == encode(t, "  Hi  ")
    function check_logits(scores, reference)
        order = partialsortperm(scores, 1:5; rev = true)
        @test order .- 1 == reference["ids"]
        @test scores[order] ≈ reference["logits"] atol = 0.002 rtol = 0
    end
    state = Caesar.Decoder(m, length(prompt.ids) + 1)
    # Split across a nontrivial convolution boundary to check state carry.
    Caesar.forward!(m, state, prompt.ids[1:7]; logits = false)
    layers = Int[]
    scores = Caesar.forward!(m, state, prompt.ids[8:end]; on_layer = i -> push!(layers, i))
    @test layers == collect(1:24)
    check_logits(scores, ref["text"])
    check_logits(Caesar.forward!(m, state, [argmax(scores) - 1]), ref["next"])
    rgb = reshape(Float32.(mod.(0:(2 * 64 * 32 * 3 - 1), 251)) ./ 255.0f0, 3, 64, 32, 2)
    progress = Tuple{Symbol, Int, Int}[]
    image = image_features(m, rgb[:, :, :, 1]; on_progress = (args...) -> push!(progress, args))
    @test progress == [(:vision, i, 24) for i in 0:24]
    @test image[1:8, :] ≈ stack(ref["image"]) atol = 0.002 rtol = 0
    @test image_features(m, rgb)[1:8, :] ≈ stack(ref["video"]) atol = 0.002 rtol = 0
    ids = [248045, 846, 198, 248053, 248056, 248056, 248054, 30]
    positions = Caesar.text_positions(0, 8)
    positions[:, 6] = [4, 4, 5]
    soft = Dict(i + 4 => image[:, i] for i in 1:2)
    check_logits(Caesar.forward!(m, Caesar.Decoder(m, 8), ids; positions, soft), ref["multimodal"])
    packed = load_model(m.dir; q4 = true)
    streamed = Int[]
    events = Tuple{Symbol, Int, Int}[]
    answer = generate(
        packed, prompt.ids; max_new_tokens = 2, on_token = id -> push!(streamed, id),
        on_progress = (event...) -> push!(events, event)
    )
    @test decode(t, answer) == "4"
    @test streamed == answer
    @test first(events) == (:prefill, 0, 24length(prompt.ids))
    @test last(events) == (:prefill, 24length(prompt.ids), 24length(prompt.ids))
end
