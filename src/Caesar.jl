# # Qwen3.5-2B, explained at 18
#
# Suppose you type **“The capital of France is”**. How could a program pick
# the next word? Qwen starts by cutting the text into pieces called *tokens*.
# Here the five pieces are `"The"`, `" capital"`, `" of"`, `" France"` and
# `" is"`. The spaces belong to the pieces too.
#
# Each piece has a number. For example, `" France"` is token 9338. Qwen
# uses that number to look up a list of 2,048 numbers called an *embedding*.
# During training, Qwen guessed the next token in examples. Each time, the
# training program adjusted its numbers to make the right answer more likely.
# These learned numbers are the *weights*. A *checkpoint* stores them.
#
# The *decoder* is the part that makes the prediction. It reads from left to
# right. By the time it reaches `" is"`, its numbers carry clues from the
# earlier words, including which country the sentence named. It gives every
# possible next token a score. If `" Paris"` scores highest, the default
# setting picks it. Now the sentence ends in “Paris”, and the decoder uses
# that new token to predict what follows. That loop is how Caesar writes.
#
# Start with `generate` below. To see how one word changes what another
# word means, read [Inside a transformer](#src-text-jl-inside-a-transformer).
# To see what Qwen receives when you send a chat message or attach a
# photo, follow the [prompt builder](#src-prompt-jl).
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
# There are two versions of `generate`. The first takes a message such as
# `"Hello!"`. It prepares the input, calls the second version with token IDs,
# then turns the IDs in the reply back into text.
#
# The loop in the second version picks one ID, sends it to `on_token` so the
# CLI can print it, and feeds it back to the decoder. The decoder remembers
# what it has already read. The loop stops when Qwen picks an end marker or
# the reply reaches the requested length.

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
# When you send a question, all its tokens are already known. Caesar can
# read several at once to build the decoder’s memory. This first read is
# called *prefill*. A long question is split into blocks to limit how much
# memory the calculation needs. Once the last block is read, the decoder
# has the scores for the first token of the answer.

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
# At temperature zero, Caesar always takes the token with the highest score.
# This is called *greedy decoding*. A positive temperature lets it draw a
# token at random. Lower temperatures favor the highest scores more strongly.
#
# Two settings narrow the draw. For example, `top_k = 20` keeps the 20
# highest-scoring tokens. With `top_p = 0.95`, Caesar goes down that shortlist
# until the tokens it has kept account for at least 95% of the chance of being
# picked. It draws from those tokens, giving more likely ones more chances.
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
