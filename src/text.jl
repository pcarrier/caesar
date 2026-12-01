# # The hybrid language model
#
# Qwen reads each token through 24 layers. A layer takes the token’s list of
# numbers, updates it, and passes it on. The layers use two ways to remember
# earlier text. Three layers update a fixed-size table as each token arrives
# (*Gated DeltaNet*). The fourth can look back at individual tokens (*full
# attention*). This pattern repeats six times.

const LM = "model.language_model."

# ## Inside a transformer
#
# Think about the word “bank” in “river bank” and “savings bank”. The token
# for “ bank” starts with the same embedding in both. For the model to use
# it differently, something from the first word has to reach the second.
# In a transformer, *self-attention* gives each token a way to gather
# information from other tokens in the same sequence.
#
# Each token’s numbers go through three learned calculations. One produces
# a *query* (what would help me here?), another a *key* (what might someone
# look for here?), and the third a *value* (what information can I pass
# along?). The query at “bank” gets compared with each available key. A
# stronger match gives that token’s value a larger share in the updated
# numbers for “bank”. Training sets the weights used to make queries, keys
# and values. The words in this particular phrase determine the shares.
# [Work through one head with numbers.](#src-text-jl-one-attention-head-by-hand)
#
# Attention is one part of a transformer layer. After sharing information
# across tokens, a small *feed-forward network* updates each token on its
# own. It can now respond to the combination of “river” and “bank”. The
# next layer starts with those updated numbers. Stacking layers lets later
# tokens draw on connections that earlier layers have already made.
#
# Qwen uses this full attention operation in six of its 24 text layers.
# The other eighteen gather context through the memory table described
# below. Its [vision encoder](#src-vision-jl-looking-across-the-frame)
# uses full attention in every layer. The original transformer diagram
# shows how attention and feed-forward layers fit together. [Attention Is All You Need, figure 1](https://arxiv.org/html/1706.03762v7#S3)

# ## From embeddings to logits
#
# Follow `x` through `forward!`. At the start, each column is the embedding
# for one token. In each layer, `mix!` adds information from the tokens read
# so far. The lines with `mlp` are the feed-forward network. They expand
# each token into more numbers, use a learned gate to control which signals
# pass, then bring it back to its original width. Before each part,
# `rmsnorm` rescales its input to keep the numbers in a manageable range.
# Each `.+=` adds an update to the numbers already there. This path for
# carrying earlier information forward is called a *residual connection*.
#
# In Julia, a name ending in `!` usually means the function changes
# something you pass in. Here `forward!` updates the decoder’s memory, so
# the next call can pick up where this one left off.
#
# To predict the next token, Qwen takes the last column and compares it with
# every entry in the original embedding table. Each result is a score called
# a *logit*. A higher score makes that token a more likely continuation.
text_positions(start, n) = repeat(reshape(start:(start + n - 1), 1, :), 3, 1)

function forward!(m, decoder, ids; positions = text_positions(decoder.next_position, length(ids)), soft = Dict(), logits = true, on_layer = Returns(nothing))
    c = m.config["text_config"]
    n = length(ids)
    0 < n <= decoder.limit - decoder.seen || throw(ArgumentError("Decoder context exceeded"))
    size(positions) == (3, n) || throw(DimensionMismatch("Expected three coordinates per token"))
    all(id -> 0 <= id < c["vocab_size"], ids) || throw(ArgumentError("Invalid token ID"))
    # Qwen counts token IDs from zero. Julia counts table columns from one.
    x = Float32.(m.weights[LM * "embed_tokens.weight"][:, ids .+ 1])
    for t in 1:n
        index = decoder.seen + t
        haskey(soft, index) && (x[:, t] = soft[index])
    end
    eps = c["rms_norm_eps"]
    angles = text_angles(c, positions)
    for (i, mem) in enumerate(decoder.layers)
        p = LM * "layers.$(i - 1)."
        z = rmsnorm(m, p * "input_layernorm", x, eps)
        x .+= mix!(mem, m, p, z, angles, decoder.seen, c)
        z = rmsnorm(m, p * "post_attention_layernorm", x, eps)
        gated = silu.(linear(m, p * "mlp.gate_proj", z)) .* linear(m, p * "mlp.up_proj", z)
        x .+= linear(m, p * "mlp.down_proj", gated)
        on_layer(i)
    end
    decoder.seen += n
    decoder.next_position = max(decoder.next_position, maximum(positions) + 1)
    logits || return nothing
    z = rmsnorm(m, LM * "norm", x[:, end:end], eps)
    return vec(linear(m, LM * "embed_tokens", z))
end

# ## Remembering earlier tokens
#
# Once the model writes “Paris”, it needs both that token and what came
# before it. The `Decoder` keeps this information between calls. A DeltaNet
# layer keeps its table and the last three inputs. A full attention layer
# keeps two lists, called *keys* and *values*, with one entry per token.
#
# `seen` counts tokens. `next_position` tells us where the next token belongs.
# These usually advance together. A picture can take several tokens arranged
# in rows and columns, so the two counters can then differ.

struct DeltaMemory
    history::Matrix{Float32}
    state::Array{Float32, 3}
end

struct KVMemory
    keys::Array{Float32, 3}
    values::Array{Float32, 3}
end

mutable struct Decoder
    layers::Vector{Union{DeltaMemory, KVMemory}}
    seen::Int
    next_position::Int
    limit::Int
end

function Decoder(m, limit)
    c = m.config["text_config"]
    dk, dv = c["linear_key_head_dim"], c["linear_value_head_dim"]
    nk, nv = c["linear_num_key_heads"], c["linear_num_value_heads"]
    layers = map(c["layer_types"]) do kind
        if kind == "linear_attention"
            history = zeros(Float32, 2dk * nk + dv * nv, c["linear_conv_kernel_dim"] - 1)
            DeltaMemory(history, zeros(Float32, dv, dk, nv))
        else
            dims = (c["head_dim"], limit, c["num_key_value_heads"])
            KVMemory(Array{Float32}(undef, dims), Array{Float32}(undef, dims))
        end
    end
    return Decoder(layers, 0, 0, limit)
end

# ## Learning what to remember
#
# Think of `S` as a table that can remember an association. The *key* is
# used to look something up, and the *value* is what the model wants to find
# there. For each token, first let some of the old memory fade. Then
# `S * key` asks what the table currently returns for this key.
#
# Suppose one number in the result is 2, but the new value says 6. The gap is
# 4. If `beta` is 0.5, the code uses half that gap, 2, as the correction.
# It writes the correction using the key, so similar keys feel more of the
# change. Finally it reads the updated table with a *query*, the lookup
# the current token needs. The layer does this several times in parallel.
# Each of these parts, called a *head*, has its own table.
function delta_rule!(memory, q, k, v, decay, beta)
    out = similar(v)
    for h in axes(v, 2), t in axes(v, 3)
        S = view(memory, :, :, h)
        kh = cld(h, size(v, 2) ÷ size(k, 2))
        key, query = view(k, :, kh, t), view(q, :, kh, t)
        S .*= decay[h, t]
        correction = beta[h, t] .* (view(v, :, h, t) .- S * key)
        S .+= correction .* key'
        @views mul!(out[:, h, t], S, query)
    end
    return out
end

# ## Local mixing and gates
#
# Word order matters. Before the memory update, this layer combines the
# current input with the three just before it. Each of the four positions
# has its own learned weights. Saving the last three inputs lets this work
# even when a new block starts halfway through a phrase.
#
# A *gate* controls how much gets through. Here `decay` sets how much old
# memory survives, `beta` sets how strongly to write the correction, and
# `gate` adjusts the result on its way to the next layer.
function mix!(mem::DeltaMemory, m, p, x, angles, seen, c)
    p *= "linear_attn."
    dk, dv = c["linear_key_head_dim"], c["linear_value_head_dim"]
    nk, nv = c["linear_num_key_heads"], c["linear_num_value_heads"]
    n = size(x, 2)
    joined = hcat(mem.history, linear(m, p * "in_proj_qkv", x))
    kernel = dropdims(weight(m, p * "conv1d.weight"); dims = 2)
    conv = sum(kernel[i, :] .* view(joined, :, i:(i + n - 1)) for i in axes(kernel, 1))
    mem.history .= view(joined, :, (n + 1):size(joined, 2))
    qkv = silu.(conv)
    unit(z) = z ./ sqrt.(sum(abs2, z; dims = 1) .+ 1.0f-6)
    q = unit(reshape(qkv[1:(dk * nk), :], dk, nk, n)) ./ sqrt(Float32(dk))
    k = unit(reshape(qkv[(dk * nk + 1):(2dk * nk), :], dk, nk, n))
    v = reshape(qkv[(2dk * nk + 1):end, :], dv, nv, n)
    beta = sigmoid.(linear(m, p * "in_proj_b", x))
    step = softplus.(linear(m, p * "in_proj_a", x) .+ weight(m, p * "dt_bias"))
    decay = exp.(-exp.(weight(m, p * "A_log")) .* step)
    y = delta_rule!(mem.state, q, k, v, decay, beta)
    gate = reshape(linear(m, p * "in_proj_z", x), dv, nv, n)
    y = rms(y, c["rms_norm_eps"]) .* weight(m, p * "norm.weight") .* silu.(gate)
    return linear(m, p * "out_proj", reshape(y, :, n))
end

# ## Full attention and three-dimensional positions
#
# The same words in a different order can mean something different. A
# query and key that only described the words would miss that clue.
# Text tokens sit on a line, so Qwen repeats the same
# position number three times. An image uses separate row and column numbers.
# `text_angles` turns these positions into angles. Rotating parts of the
# queries and keys lets their comparison depend on how far apart they are.
function text_angles(c, positions)
    r = c["rope_parameters"]
    half = round(Int, c["head_dim"] * r["partial_rotary_factor"] / 2)
    axes_for_freq = ones(Int, half)
    for axis in 2:3
        stop = min(half, 3 * r["mrope_section"][axis])
        axes_for_freq[axis:3:stop] .= axis
    end
    freq = Float32(r["rope_theta"]) .^ (-Float32.(0:(half - 1)) ./ half)
    return freq .* positions[axes_for_freq, :]
end

# ## One attention head by hand
#
# At “bank” in “river bank”, both tokens are available to look at. Suppose
# a tiny head gives “bank” a query of 1. Give “river” and “bank” keys of
# 1 and 0, and values of 6 and 2. These are made-up numbers so we can do
# the same calculation as the loop below in four lines of Julia.
#
# ```julia
# scores = 1 .* [1, 0]                    # query times each key
# weights = exp.(scores)
# shares = weights ./ sum(weights)        # about [0.73, 0.27]
# sum(shares .* [6, 2])                   # about 4.92
# ```
#
# Turning scores into positive shares that add to one is called *softmax*.
# “River” supplies about 73% of this head’s mixture, so the result is
# closer to its value of 6. If both keys matched equally well, each would
# supply half and the result would be 4.
#
# A real Qwen head compares lists of 256 numbers. It multiplies matching
# entries, adds the products (a *dot product*), and divides by √256 so the
# scores stay on a useful scale. Eight query heads do this in parallel and
# can learn different ways to match. They share two sets of keys and values
# to save space. The final `o_proj` mixes the heads’ outputs together.
#
# The `prefix` in the loop is the *causal mask*. At “river” only the first
# token is visible. At “bank” both are. This rule also holds while reading
# a whole prompt in one call. When the next token arrives, its query can
# reuse the keys and values already saved in `mem`.
function mix!(mem::KVMemory, m, p, x, angles, seen, c)
    p *= "self_attn."
    d, heads, nk = c["head_dim"], c["num_attention_heads"], c["num_key_value_heads"]
    n, eps = size(x, 2), c["rms_norm_eps"]
    packed = reshape(linear(m, p * "q_proj", x), 2d, heads, n)
    q = rotate!(rmsnorm(m, p * "q_norm", view(packed, 1:d, :, :), eps), angles)
    gate = view(packed, (d + 1):2d, :, :)
    k = reshape(linear(m, p * "k_proj", x), d, nk, n)
    k = rotate!(rmsnorm(m, p * "k_norm", k, eps), angles)
    v = reshape(linear(m, p * "v_proj", x), d, nk, n)
    span = (seen + 1):(seen + n)
    mem.keys[:, span, :] .= PermutedDimsArray(k, (1, 3, 2))
    mem.values[:, span, :] .= PermutedDimsArray(v, (1, 3, 2))
    out = similar(q)
    for h in 1:heads, t in 1:n
        kh = cld(h, heads ÷ nk)
        # Token t can look back at earlier tokens and at itself.
        prefix = 1:(seen + t)
        @views scores = (mem.keys[:, prefix, kh]' * q[:, h, t]) ./ sqrt(Float32(d))
        probabilities!(scores)
        @views mul!(out[:, h, t], mem.values[:, prefix, kh], scores)
    end
    return linear(m, p * "o_proj", reshape(out .* sigmoid.(gate), :, n))
end
