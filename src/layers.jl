# # The math shared by both networks
#
# Both the text and vision models build new numbers out of the ones they
# already have. A *linear layer* multiplies each input by a learned weight
# and adds up the products. With inputs 2 and 3 and weights 4 and 5, one
# output would be `2 × 4 + 3 × 5 = 23`.
#
# A matrix is a table of numbers. In `W' * x`, each column of `W` holds the
# weights for one output, and each column of `x` holds one token’s inputs.
# One matrix multiplication does all those weighted sums. The small functions
# below also let a layer add a fixed offset (`bias`), control how much of a
# value passes through (`sigmoid`), or rescale a column (`rms`).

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
# Think of two numbers as a point on a circle. Turning it a quarter turn
# moves `(1, 0)` to `(0, 1)`. Qwen pairs up numbers from a query or key and
# turns each pair by an angle that depends on its position.
#
# Why turn them? When a query and a key are compared later, the difference
# between their turns carries information about the distance between their
# positions. The sines and cosines below do the turning.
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
# While reading a prompt, the model applies the same weights to several
# tokens. Caesar copies a small block of weights into a temporary array and
# lets Julia’s matrix library, BLAS, use it for all those tokens. The next
# layer can reuse the space.
#
# While writing an answer, there is only one new token. Each output needs
# just one weighted sum. Julia threads can calculate different outputs at
# the same time. Each thread reads the stored weights as it needs them.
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
# Some of the weights may still be on disk when a layer needs them. Waiting
# for them can take longer than doing the math. `read_ahead` tells macOS
# which block of weights comes next, so it has a chance to start reading early.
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
# Apple ships a library called Accelerate for calculations such as matrix
# multiplication. Caesar’s command-line tools use it on a Mac. The suffix
# below selects the version that uses the same size of integer as Julia for
# row and column numbers.
function native_blas!()
    return if Sys.isapple()
        BLAS.lbt_forward(
            "/System/Library/Frameworks/Accelerate.framework/Accelerate";
            suffix_hint = "\x1a\$NEWLAPACK\$ILP64"
        )
    end
end
