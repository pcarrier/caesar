# # Assembling a chat prompt
#
# When you type “Hello!”, Qwen also needs to know who said it and whose turn
# comes next. Caesar adds the chat markers Qwen learned during training. One
# marks the start of your message, another marks its end, and the next says
# the assistant is about to speak. By default Caesar also closes the
# `<think>` section so the reply can begin.

# ## Mixing tokens and coordinates
#
# A picture has to fit into the same sequence as the words around it. Caesar
# reserves one place for each group of image patches. The token ID at each
# of those places says “image here”. The `soft` dictionary holds the actual
# list of numbers describing that part of the picture.
#
# Every place also gets three position numbers for time, row and column.
# For an ordinary text token at position 5, all three are 5. If a picture
# starts at 5, its top-left group gets `(5, 5, 5)` and the group to its
# right gets `(5, 5, 6)`. Text resumes past the largest picture coordinate.
# The decoder still reads the whole sequence in order.
function prepare_prompt(m, t, text; media = [], chat = true, thinking = false, on_progress = Returns(nothing))
    ids = Int[]
    coords = NTuple{3, Int}[]
    soft = Dict{Int, AbstractVector{Float32}}()
    cursor = 0
    pending = IOBuffer()
    chat && print(pending, "<|im_start|>user\n")
    function flush_text()
        tokens = encode(t, String(take!(pending)))
        append!(ids, tokens)
        append!(coords, ((i, i, i) for i in cursor:(cursor + length(tokens) - 1)))
        return cursor += length(tokens)
    end
    function insert(kind, features, w, h)
        print(pending, "<|vision_start|>")
        flush_text()
        nx, ny = w ÷ 32, h ÷ 32
        size(features, 2) == nx * ny || throw(DimensionMismatch("Visual grid and features differ"))
        for y in 0:(ny - 1), x in 0:(nx - 1)
            push!(ids, m.config[string(kind) * "_token_id"])
            push!(coords, (cursor, cursor + y, cursor + x))
            soft[length(ids)] = view(features, :, 1 + x + nx * y)
        end
        cursor += max(nx, ny)
        return print(pending, "<|vision_end|>")
    end
    for (kind, file) in media
        path = abspath(file)
        isfile(path) || throw(ArgumentError("Missing media file $path"))
        info = visual_stream(path)
        if kind == :image
            w, h = frame_size(info.width, info.height, 65536, 16777216)
            insert(kind, image_features(m, read_frame(path, w, h); on_progress), w, h)
        elseif kind == :video
            times = video_times(info)
            w, h = frame_size(info.width, info.height, 4096, 25165824 ÷ length(times))
            for pair in Iterators.partition(times, 2)
                frames = stack(read_frame(path, w, h; time) for time in pair)
                print(pending, "<", format_timestamp(sum(pair) / 2), " seconds>")
                insert(kind, image_features(m, frames; on_progress), w, h)
            end
        else
            throw(ArgumentError("Expected an image or video, got $kind"))
        end
    end
    content = chat ? (isempty(media) ? strip(text) : rstrip(text)) : text
    print(pending, content)
    if chat
        print(pending, "<|im_end|>\n<|im_start|>assistant\n<think>\n")
        thinking || print(pending, "\n</think>\n\n")
    end
    flush_text()
    positions = isempty(coords) ? zeros(Int, 3, 0) : stack(coords)
    return (; ids, soft, positions)
end

format_timestamp(t) = @sprintf("%.1f", t)

# ## Reading images and video
#
# FFmpeg turns a file into red, green and blue pixel values. Caesar resizes
# each frame so its width and height are multiples of 32. That way the
# vision model can cut it into 16-by-16 squares and group neighboring squares
# in twos along each side.
#
# For video, Caesar samples frames along the clip and reads them in pairs.
# It puts the time halfway between the two frames into the prompt, so Qwen
# can tell when something happened. If a frame is left over, Caesar pairs
# it with a copy of itself.
function frame_size(w, h, min_pixels, max_pixels)
    max(w, h) <= 200min(w, h) || throw(ArgumentError("Image aspect ratio exceeds 200:1"))
    width, height = max.(32, 32 .* round.(Int, (w, h) ./ 32))
    if width * height > max_pixels
        scale = sqrt(max_pixels / (w * h))
        return max.(32, 32 .* floor.(Int, (w, h) .* (scale / 32)))
    elseif width * height < min_pixels
        scale = sqrt(min_pixels / (w * h))
        return 32 .* ceil.(Int, (w, h) .* (scale / 32))
    end
    return width, height
end

function read_frame(path, width, height; time = nothing)
    timing = isnothing(time) ? String[] : ["-ss", string(time)]
    filter = "scale=$width:$height:flags=bicubic"
    raw = read(`ffmpeg -v error -nostdin $timing -i $path -map 0:v:0 -frames:v 1 -vf $filter -f rawvideo -pix_fmt rgb24 pipe:1`)
    length(raw) == 3width * height || error("Could not decode frame from $path")
    return reshape(Float32.(raw) ./ 255.0f0, 3, width, height)
end

function video_times(info)
    s = info.stream
    duration = parse(Float64, get(s, "duration", get(info.format, "duration", "0")))
    duration > 0 || error("Video duration is unavailable")
    a, b = parse.(Int, split(s["avg_frame_rate"], '/'))
    rate = a / b
    isfinite(rate) && rate > 0 || error("Video frame rate is unavailable")
    frames = something(tryparse(Int, get(s, "nb_frames", "")), max(1, round(Int, duration * rate)))
    n = clamp(round(Int, 2duration), min(4, frames), min(32, frames))
    times = round.(Int, range(0, frames - 1; length = n)) ./ rate
    isodd(n) && push!(times, last(times))
    return times
end

function visual_stream(path)
    fields = "stream=width,height,avg_frame_rate,nb_frames,duration:stream_side_data=rotation:format=duration"
    info = JSON.parse(read(`ffprobe -v error -select_streams v:0 -show_entries $fields -of json $path`, String))
    isempty(info["streams"]) && error("No visual stream in $path")
    stream = first(info["streams"])
    width, height = stream["width"], stream["height"]
    rotation = sum(get(d, "rotation", 0) for d in get(stream, "side_data_list", []); init = 0)
    if isodd(round(Int, rotation / 90))
        width, height = height, width
    end
    return (; width, height, stream, format = info["format"])
end
