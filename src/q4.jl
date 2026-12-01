# # Keeping weights in four bits
#
# To generate each token, Qwen reads its weights again. On a laptop this can
# take longer than the math. The optional `--q4` setting makes the decoder
# weights smaller by rounding them. That saves reading time and can change
# which token wins.
#
# Take a group of 32 weights. They share one step size, called the *scale*.
# If the scale is 0.25, a weight of 0.72 rounds to three steps and reads
# back as 0.75. Each step count is an integer from −7 to 7. Two counts fit
# in one byte. The calculations still use 32-bit numbers.
struct Q4Matrix <: AbstractMatrix{Float32}
    scales::Matrix{Float16}
    codes::Array{UInt8, 3}
end

const Q4_GROUP = 32
const Q4_HALF = Q4_GROUP ÷ 2
Base.size(w::Q4Matrix) = (Q4_GROUP * size(w.scales, 1), size(w.scales, 2))
low(code) = Float32(Int32(code & 0x0f) - 8)
high(code) = Float32(Int32(code >> 4) - 8)

function Base.getindex(w::Q4Matrix, i::Int, j::Int)
    @boundscheck checkbounds(w, i, j)
    group, slot = divrem(i - 1, Q4_GROUP)
    code = w.codes[slot % Q4_HALF + 1, group + 1, j]
    return Float32(w.scales[group + 1, j]) * (slot < Q4_HALF ? low(code) : high(code))
end

function pack_groups(weights)
    blocks = reshape(Float32.(weights), Q4_GROUP, :, size(weights, 2))
    scales = Float16.(maximum(abs, blocks; dims = 1) ./ 7.0f0)
    divisor = ifelse.(iszero.(scales), 1.0f0, Float32.(scales))
    # Adding 8 lets us store a negative step count in four unsigned bits.
    levels = UInt8.(8 .+ clamp.(round.(Int, blocks ./ divisor), -7, 7))
    codes = levels[1:Q4_HALF, :, :] .| (levels[(Q4_HALF + 1):end, :, :] .<< 4)
    return dropdims(scales; dims = 1), codes
end

# ## Multiplying packed weights
#
# When several tokens need the same weights, Caesar unpacks a small block
# once and uses it for all of them. For a single token it can work directly
# from the bytes. It reads the two counts in each byte, multiplies each by
# its matching input, and adds the products. All 32 weights in a group share
# a scale, so it can multiply the group’s sum by that scale just once.
function unpack_tile!(tile, w::Q4Matrix, cols)
    blocks = reshape(tile, Q4_GROUP, size(w.scales, 1), :)
    codes = view(w.codes, :, :, cols)
    scales = reshape(view(w.scales, :, cols), 1, size(w.scales, 1), :)
    @views blocks[1:Q4_HALF, :, :] .= low.(codes) .* scales
    @views blocks[(Q4_HALF + 1):end, :, :] .= high.(codes) .* scales
    return tile
end

function neuron_dot(w::Q4Matrix, j, input)
    total = 0.0f0
    @inbounds for group in axes(w.scales, 1)
        first = (group - 1) * Q4_GROUP
        subtotal = 0.0f0
        @simd for i in 1:Q4_HALF
            code = w.codes[i, group, j]
            subtotal += low(code) * input[first + i] + high(code) * input[first + i + Q4_HALF]
        end
        total += Float32(w.scales[group, j]) * subtotal
    end
    return total
end

# ## Building a reusable local cache
#
# The first run with `--q4` makes a second file containing the smaller
# weights. Caesar converts a few columns at a time so the whole conversion
# can fit on a laptop. It writes the scale values and packed bytes for each
# matrix in a fixed order so it can find them again.
#
# Caesar uses a temporary name while it writes. Only a complete file gets
# the final name, so a second run can safely open and reuse it.
function pack_decoder!(m, on_progress)
    names = sort([k for (k, w) in m.weights if startswith(k, LM) && ndims(w) == 2])
    shard = realpath(joinpath(m.dir, SHARD))
    st = stat(shard)
    signature = join(("q4-v1", shard, st.device, st.inode, st.size, st.mtime, st.ctime), '\n')
    root = joinpath(get(ENV, "XDG_CACHE_HOME", joinpath(homedir(), ".cache")), "caesar", "packed")
    mkpath(root)
    file = joinpath(root, bytes2hex(sha256(signature)) * ".q4")
    expected = sum(length(m.weights[k]) ÷ Q4_GROUP * (Q4_HALF + 2) for k in names)
    ready() = isfile(file) && filesize(file) == expected
    if !ready()
        mkpidlock(file * ".pid"; stale_age = 15) do
            ready() && return
            mktemp(root) do tmp, io
                offset = 0
                on_progress(:packing, 0, expected)
                for name in names
                    w = m.weights[name]
                    input, output = size(w)
                    groups = input ÷ Q4_GROUP
                    input % Q4_GROUP == 0 || error("Unaligned Q4 matrix: $name")
                    codes_start = offset + 2groups * output
                    for cols in Iterators.partition(1:output, max(1, (1 << 19) ÷ input))
                        scales, codes = pack_groups(view(w, :, cols))
                        seek(io, offset + 2groups * (first(cols) - 1))
                        write(io, scales)
                        seek(io, codes_start + Q4_HALF * groups * (first(cols) - 1))
                        write(io, codes)
                        on_progress(:packing, offset + (Q4_HALF + 2) * groups * last(cols), expected)
                    end
                    offset += (Q4_HALF + 2) * groups * output
                end
                close(io)
                filesize(tmp) == expected || error("Incomplete Q4 cache")
                mv(tmp, file; force = true)
            end
        end
    end
    open(file) do io
        offset = 0
        for name in names
            input, output = size(m.weights[name])
            groups = input ÷ Q4_GROUP
            scales = Mmap.mmap(io, Matrix{Float16}, (groups, output), offset; grow = false)
            offset += sizeof(scales)
            codes = Mmap.mmap(io, Array{UInt8, 3}, (Q4_HALF, groups, output), offset; grow = false)
            offset += sizeof(codes)
            m.weights[name] = Q4Matrix(scales, codes)
        end
    end
    return m
end
