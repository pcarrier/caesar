# # The math shared by both networks
#
# A linear layer computes `W' * x`. Each column of `W` holds the weights of
# one output neuron. Each column of `x` holds the features of one token.
# The same projection serves the text decoder and the vision encoder.

weight(m, name) = Float32.(m.weights[name])
function linear(m, name, x)
    w = m.weights[name * ".weight"]
    read_ahead(w)
    return project(w, x)
end
affine(m, name, x) = linear(m, name, x) .+ weight(m, name * ".bias")
sigmoid(x) = inv(1.0f0 + exp(-x))
silu(x) = x * sigmoid(x)
softplus(x) = max(x, 0.0f0) + log1p(exp(-abs(x)))
gelu(x) = 0.5f0 * x * (1.0f0 + tanh(0.79788456f0 * (x + 0.044715f0 * x^3)))
rms(x, eps) = x ./ sqrt.(sum(abs2, x; dims = 1) ./ size(x, 1) .+ Float32(eps))
rmsnorm(m, p, x, eps) = rms(x, eps) .* (1.0f0 .+ weight(m, p * ".weight"))
function probabilities!(x)
    x .= exp.(x .- maximum(x))
    return x ./= sum(x)
end

# ## Rotary pairs
#
# Rotate corresponding channels in the first and second halves of the rotary
# subspace. A table of angles separates the rotation itself from the choice
# of text, temporal or spatial coordinates.
function rotate!(x, angles)
    half = size(angles, 1)
    c = reshape(cos.(angles), half, 1, :)
    s = reshape(sin.(angles), half, 1, :)
    a, b = copy(view(x, 1:half, :, :)), view(x, (half + 1):2half, :, :)
    @views x[1:half, :, :] .= c .* a .- s .* b
    b .= s .* a .+ c .* b
    return x
end

# ## Multiplying the weights
#
# A prompt has many columns. Convert a tile of weights and let BLAS reuse it
# across those columns. The scratch space belongs to the current Julia task
# and is reused by every layer.
#
# Generating a token has just one column. Each output then reduces to a dot
# product. Read BF16 weights directly, widen each value as it is used, and
# distribute independent output neurons across Julia threads.
const TILE_KEY = gensym(:caesar_tile)

function neuron_dot(weights, j, input)
    total = 0.0f0
    @inbounds @simd for i in eachindex(input)
        total += Float32(weights[i, j]) * input[i]
    end
    return total
end

unpack_tile!(tile, w, cols) = copyto!(tile, view(w, :, cols))

function project(w::AbstractMatrix, x::AbstractMatrix{Float32})
    input, output = size(w)
    size(x, 1) == input || throw(DimensionMismatch("Projection input width"))
    y = Matrix{Float32}(undef, output, size(x, 2))
    if size(x, 2) == 1
        token = vec(x)
        Threads.@threads for j in axes(w, 2)
            y[j] = neuron_dot(w, j, token)
        end
        return y
    end
    rows = min(output, max(1, (1 << 20) ÷ input))
    scratch = get!(Vector{Float32}, task_local_storage(), TILE_KEY)
    length(scratch) < input * rows && resize!(scratch, input * rows)
    tile = reshape(view(scratch, 1:(input * rows)), input, rows)
    for cols in Iterators.partition(axes(w, 2), rows)
        part = view(tile, :, 1:length(cols))
        unpack_tile!(part, w, cols)
        @views mul!(y[cols, :], part', x)
    end
    return y
end

# ## Reading mapped weights on macOS
#
# When a BF16 matrix is larger than the free memory, fetching its pages can
# dominate the multiplication. Tell macOS which matrix we are about to use.
# The kernel can decline the hint and page the data in on demand.
function read_ahead(w)
    if Sys.isapple() && w isa Matrix{BFloat16} && sizeof(w) >= 4096
        try
            Mmap.madvise!(w, Mmap.MADV_WILLNEED)
        catch err
            err isa SystemError || rethrow()
        end
    end
    return nothing
end

# ## Native matrix multiplication
#
# The CLI and benchmark route BLAS to Apple's Accelerate framework on macOS.
# Julia uses 64-bit BLAS indices, so select the matching system entry points.
# Library callers can keep their own BLAS configuration.
function native_blas!()
    return if Sys.isapple()
        BLAS.lbt_forward(
            "/System/Library/Frameworks/Accelerate.framework/Accelerate";
            suffix_hint = "\x1a\$NEWLAPACK\$ILP64"
        )
    end
end
