# # From pixels to vision tokens
#
# The vision encoder reads two frames at a time. A still image supplies the
# same frame twice. A patch contains a 16×16 square from each frame in all
# three color channels. Neighboring patches travel together in 2×2 groups so
# that their features can later merge into a single language-model token.

# ## Merging into the language model
#
# The tower applies 24 transformer blocks. Normalize each patch, concatenate
# the four neighbors, and run the merger MLP to obtain one embedding in the
# language model's 2048-dimensional space.
function image_features(m, frames::AbstractArray{Float32, 4}; on_progress = Returns(nothing))
    c = m.config["vision_config"]
    patch, merge = c["patch_size"], c["spatial_merge_size"]
    channels, w, h, time = size(frames)
    channels == 3 && time == c["temporal_patch_size"] &&
        all(n -> n > 0 && n % (patch * merge) == 0, (w, h)) ||
        throw(ArgumentError("Expected two RGB frames with sides divisible by $(patch * merge)"))
    base = "model.visual."
    data = patches(2.0f0 .* frames .- 1.0f0, patch, merge)
    wpatch = m.weights[base * "patch_embed.proj.weight"]
    x = project(reshape(wpatch, :, c["hidden_size"]), data) .+ weight(m, base * "patch_embed.proj.bias")
    pos, angles = visual_positions(m, w ÷ patch, h ÷ patch, c)
    x .+= pos
    on_progress(:vision, 0, c["depth"])
    for i in 0:(c["depth"] - 1)
        p = base * "blocks.$i."
        x .+= vision_attention(m, p * "attn.", layernorm(m, p * "norm1", x), angles, c)
        z = gelu.(affine(m, p * "mlp.linear_fc1", layernorm(m, p * "norm2", x)))
        x .+= affine(m, p * "mlp.linear_fc2", z)
        on_progress(:vision, i + 1, c["depth"])
    end
    merged = reshape(layernorm(m, base * "merger.norm", x), c["hidden_size"] * merge^2, :)
    z = affine(m, base * "merger.linear_fc1", merged)
    return affine(m, base * "merger.linear_fc2", 0.5f0 .* z .* (1.0f0 .+ erf.(z ./ sqrt(2.0f0))))
end

"""Encode a resized RGB image with shape (channel, x, y) and values in [0,1]."""
image_features(m, rgb::AbstractArray{Float32, 3}; kwargs...) = image_features(m, stack((rgb, rgb)); kwargs...)

# ## Dividing frames into patches

function patches(frames, patch, merge)
    channels, width, height, time = size(frames)
    nx, ny = width ÷ patch, height ÷ patch
    grid = reshape(frames, channels, patch, merge, nx ÷ merge, patch, merge, ny ÷ merge, time)
    packed = permutedims(grid, (2, 5, 8, 1, 3, 6, 4, 7))
    return reshape(packed, patch^2 * time * channels, :)
end

# ## Locating each patch
#
# Stretch the learned square position grid to the image's aspect ratio by
# bilinear interpolation. Rotary angles separately encode the patch row and
# column. Both use the same order as the packed patch groups above.
function visual_positions(m, nx, ny, c)
    merge = c["spatial_merge_size"]
    coords = vec(
        [
            (u + merge * bx, v + merge * by) for u in 0:(merge - 1), v in 0:(merge - 1),
                bx in 0:(nx ÷ merge - 1), by in 0:(ny ÷ merge - 1)
        ]
    )
    xs, ys = first.(coords), last.(coords)
    table = m.weights["model.visual.pos_embed.weight"]
    side = isqrt(size(table, 2))
    col = Float32.(xs) .* ((side - 1) / Float32(nx - 1))
    row = Float32.(ys) .* ((side - 1) / Float32(ny - 1))
    positions = zeros(Float32, size(table, 1), length(coords))
    for (x, wx) in ((floor.(Int, col), 1 .- mod.(col, 1)), (ceil.(Int, col), mod.(col, 1))),
            (y, wy) in ((floor.(Int, row), 1 .- mod.(row, 1)), (ceil.(Int, row), mod.(row, 1)))
        indices = clamp.(x, 0, side - 1) .+ side .* clamp.(y, 0, side - 1) .+ 1
        positions .+= Float32.(table[:, indices]) .* (wx .* wy)'
    end
    quarter = c["hidden_size"] ÷ c["num_heads"] ÷ 4
    freq = 10000.0f0 .^ (-Float32.(0:(quarter - 1)) ./ quarter)
    angles = vcat(freq * Float32.(ys)', freq * Float32.(xs)')
    return positions, angles
end

function layernorm(m, p, x)
    centered = x .- sum(x; dims = 1) ./ size(x, 1)
    return rms(centered, 1.0f-6) .* weight(m, p * ".weight") .+ weight(m, p * ".bias")
end

# ## Looking across the frame
#
# Every patch can attend to every other patch in the frame pair. Computing
# scores for a block of queries at a time bounds the scratch space while
# preserving the full softmax over keys.
function vision_attention(m, p, x, angles, c)
    heads, n = c["num_heads"], size(x, 2)
    d = size(x, 1) ÷ heads
    qkv = reshape(affine(m, p * "qkv", x), d, heads, 3, n)
    q, k, v = eachslice(qkv; dims = 3)
    rotate!(q, angles)
    rotate!(k, angles)
    out = similar(q)
    for h in 1:heads, span in Iterators.partition(1:n, 128)
        @views scores = (k[:, h, :]' * q[:, h, span]) ./ sqrt(Float32(d))
        foreach(probabilities!, eachcol(scores))
        @views mul!(out[:, h, span], v[:, h, :], scores)
    end
    return affine(m, p * "proj", reshape(out, :, n))
end
