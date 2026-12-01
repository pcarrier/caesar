# # The hybrid language model
#
# Qwen reads each token through 24 layers. A layer takes the token’s list of
# numbers, updates it, and passes it on. The layers use two ways to remember
# earlier text. Three layers update a fixed-size table as each token arrives
# (*Gated DeltaNet*). The fourth can look back at individual tokens (*full
# attention*). This pattern repeats six times.

const LM = "model.language_model."

# ## From embeddings to logits
#
# Follow `x` through `forward!`. At the start, each column is the embedding
# for one token. In each layer, `mix!` adds information from the tokens read
# so far. Then the three `mlp` multiplications calculate a second update for
# each column on its own. The `.+=` lines add both updates to what the token
# already carries.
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
# Imagine finishing “The capital of France is”. At the last token, an
# attention head can give “France” more weight than “The”. It does this by
# comparing the current *query* with the *key* stored for each token up to
# this one. Those scores decide how much of each token’s *value* to include
# in the result. Several heads can pick up different clues.
#
# Position matters too. Text tokens sit on a line, so Qwen repeats the same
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
