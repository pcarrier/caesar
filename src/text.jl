# # The hybrid language model
#
# Qwen3.5-2B repeats three Gated DeltaNet layers followed by one full attention
# layer. Their memories have different shapes. A DeltaNet head keeps a small
# matrix and the last three convolution inputs. An attention head stores a key
# and a value for each token. Each generation starts with fresh state.

const LM = "model.language_model."

# ## From embeddings to logits
#
# Each layer first adds its token mixer to the residual stream, then adds a
# gated feed-forward update. At the end, the same table that embedded the
# input tokens scores candidate continuations. Only the final column needs
# the large vocabulary projection during generation.
text_positions(start, n) = repeat(reshape(start:(start + n - 1), 1, :), 3, 1)

function forward!(m, decoder, ids; positions = text_positions(decoder.next_position, length(ids)), soft = Dict(), logits = true, on_layer = Returns(nothing))
    c = m.config["text_config"]
    n = length(ids)
    0 < n <= decoder.limit - decoder.seen || throw(ArgumentError("Decoder context exceeded"))
    size(positions) == (3, n) || throw(DimensionMismatch("Expected three coordinates per token"))
    all(id -> 0 <= id < c["vocab_size"], ids) || throw(ArgumentError("Invalid token ID"))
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
# Allocate the layer memories once for this conversation. The position of
# the next text token can differ from the number seen when the prompt has
# image or video tokens.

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
# The matrix S maps a key to a value. First decay the old memory. Look up its
# prediction for the current key, then write back a fraction of the error as
# an outer product. Reading with the query yields the output. This same rule
# handles a whole prompt or one more generated token.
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
# A four-tap convolution lets adjacent tokens interact before the memory
# update. The history carries the convolution across prompt blocks. Each key
# and query has unit length, and each head learns separate decay and write gates.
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
# For text, the temporal, row and column coordinates are identical. An image
# supplies distinct row and column coordinates. Interleave the three axes
# across frequencies, rotating the first quarter of each query and key head.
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
        prefix = 1:(seen + t)
        @views scores = (mem.keys[:, prefix, kh]' * q[:, h, t]) ./ sqrt(Float32(d))
        probabilities!(scores)
        @views mul!(out[:, h, t], mem.values[:, prefix, kh], scores)
    end
    return linear(m, p * "o_proj", reshape(out .* sigmoid.(gate), :, n))
end
