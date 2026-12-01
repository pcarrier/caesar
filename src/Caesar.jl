# # Qwen3.5-2B, explained at 18
#
# Suppose you type **“The capital of France is”**. The tokenizer breaks that
# string into pieces called *tokens*, each with an integer ID. A table turns
# each ID into a list of numbers. Training shaped those numbers, and the
# billions of other numbers in the checkpoint, to help predict what comes next.
#
# Imagine trying to finish the sentence while reading it left to right. You
# might remember that it asks for a capital city, then look back to check
# which country it named. Qwen has two mathematical ways to use earlier words.
# Most layers update a fixed-size memory as they read. Every fourth layer can
# compare the current token with individual earlier tokens. Both change the
# current token’s list of numbers to reflect what came before it.
#
# The final layer gives every possible next token a score. If the token for
# “ Paris” has the highest score, greedy decoding appends it. The model reads
# that token and scores the next one. Repeating this step produces an answer.
# With an image, a second network first turns small groups of pixels into
# lists of numbers that the same decoder can read alongside the words.
#
# Follow one answer through the functions below. `generate` prepares the
# prompt, asks the decoder for the next token and turns the result back into
# text. The [decoder](#src-text-jl) works on one column of numbers per token.
# The [prompt builder](#src-prompt-jl) handles chat markers and images.
module Caesar

using BFloat16s, DataStructures, JSON, LinearAlgebra, Mmap, Printf, Random, Unicode
using SpecialFunctions: erf
using FileWatching.Pidfile: mkpidlock
using SHA: sha256

export load_model, Tokenizer, generate, encode, decode, image_features, prepare_prompt

struct Model
    dir::String
    config::Dict{String, Any}
    weights::Dict{String, AbstractArray}
end

# ## Generating an answer
#
# The text entry point hands token IDs and any image embeddings to the same
# generation loop. A decoder carries the conversation's memory between steps.
# Each new ID is sent to the caller as soon as it is chosen.

function generate(m::Model, text::AbstractString; tokenizer = Tokenizer(m), media = [], chat = true, thinking = false, on_progress = Returns(nothing), kwargs...)
    prompt = prepare_prompt(m, tokenizer, text; media, chat, thinking, on_progress)
    ids = generate(m, prompt.ids; prompt.soft, prompt.positions, on_progress, kwargs...)
    return decode(tokenizer, ids)
end

const STOP_TOKENS = (248044, 248046)  # end of text, end of turn

function generate(
        m::Model, ids::AbstractVector{<:Integer}; max_new_tokens = 32, temperature = 0,
        top_k = 20, top_p = 0.95, rng = Random.default_rng(), block_size = 64, soft = Dict(),
        on_token = Returns(nothing), on_progress = Returns(nothing), positions = text_positions(0, length(ids))
    )
    isempty(ids) && throw(ArgumentError("Prompt must contain at least one token"))
    max_new_tokens >= 0 && isfinite(temperature) && temperature >= 0 && top_k >= 0 &&
        0 < top_p <= 1 && block_size > 0 || throw(ArgumentError("Invalid generation parameters"))
    limit = length(ids) + max(0, max_new_tokens - 1)
    limit <= m.config["text_config"]["max_position_embeddings"] || throw(ArgumentError("Context exceeded"))
    size(positions) == (3, length(ids)) || throw(DimensionMismatch("Invalid prompt positions"))
    max_new_tokens == 0 && return Int[]
    decoder = Decoder(m, limit)
    scores = prefill!(m, decoder, ids, positions, soft, block_size, on_progress)
    output = Int[]
    for step in 1:max_new_tokens
        id = sample_token(scores, temperature, top_k, top_p, rng)
        id in STOP_TOKENS && break
        push!(output, id)
        on_token(id)
        step < max_new_tokens && (scores = forward!(m, decoder, [id]))
    end
    return output
end

# ## Reading the prompt
#
# Prefill reads the tokens we already know. Work in blocks to bound memory.
# Every block updates the decoder, and the last one scores the first new token.

function prefill!(m, decoder, ids, positions, soft, block_size, on_progress)
    scores = nothing
    depth = length(decoder.layers)
    work = depth * length(ids)
    on_progress(:prefill, 0, work)
    for span in Iterators.partition(eachindex(ids), block_size)
        on_layer(i) = on_progress(:prefill, (first(span) - 1) * depth + length(span) * i, work)
        scores = forward!(m, decoder, view(ids, span); positions = view(positions, :, span), soft, on_layer, logits = last(span) == length(ids))
    end
    return scores
end

# ## Choosing the next token
#
# Greedy decoding chooses the largest score. Sampling draws from the highest
# scoring candidates after temperature scaling and a cumulative probability
# cutoff. Stop at either Qwen's end-of-text or end-of-turn marker.
function sample_token(scores, temperature, top_k, top_p, rng)
    temperature == 0 && return argmax(scores) - 1
    k = top_k == 0 ? length(scores) : min(top_k, length(scores))
    ids = partialsortperm(scores, 1:k; rev = true)
    candidates = scores[ids]
    weights = exp.((candidates .- first(candidates)) ./ temperature)
    cumulative = cumsum(weights)
    cutoff = searchsortedfirst(cumulative, top_p * last(cumulative))
    return ids[searchsortedfirst(cumulative, rand(rng) * cumulative[cutoff])] - 1
end

include("text.jl")
include("prompt.jl")
include("tokenizer.jl")
include("vision.jl")
include("layers.jl")
include("checkpoint.jl")
include("q4.jl")

end
