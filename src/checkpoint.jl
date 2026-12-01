# # Getting the checkpoint on first run
#
# Pin a revision, byte count and SHA-256 for each required asset. A warm start
# checks sizes without rereading gigabytes of weights. Explicit verification
# hashes existing files as well. Only completed downloads become visible to
# the model loader.

const MODEL_ID = "Qwen/Qwen3.5-2B"
const REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
const SHARD = "model.safetensors-00001-of-00001.safetensors"
default_model_dir() = joinpath(
    get(ENV, "XDG_CACHE_HOME", joinpath(homedir(), ".cache")),
    "caesar", MODEL_ID, REVISION
)

const MODEL_FILES = [
    ("config.json", 2908, "ed1c1723241f23f7f4e23430759cbd7dcfb4103cbdfe052bfe7626b57c2615b4"),
    ("tokenizer.json", 12807982, "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"),
    (SHARD, 4548221488, "aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1"),
]

function fetch_model(dir = default_model_dir(); verify = false)
    matches(name, size) = isfile(joinpath(dir, name)) && filesize(joinpath(dir, name)) == size
    !verify && all(f -> matches(f[1], f[2]), MODEL_FILES) && return dir
    mkpath(dir)
    lock = joinpath(dir, "download.pid")
    isfile(lock) && println(stderr, "Waiting for the current Qwen download…")
    mkpidlock(lock; stale_age = 15) do
        for (name, size, digest) in MODEL_FILES
            path = joinpath(dir, name)
            if matches(name, size)
                !verify || bytes2hex(open(sha256, path)) == digest ||
                    error("Checksum mismatch in $path")
                continue
            end
            url = "https://huggingface.co/$MODEL_ID/resolve/$REVISION/$name"
            part = path * ".part"
            println(stderr, "Fetching $name ($(round(size / 1.0e6; digits = 1)) MB)")
            if !isfile(part) || filesize(part) < size
                run(`curl --fail --location --retry 3 --continue-at - --progress-bar --output $part $url`)
            end
            if filesize(part) != size || bytes2hex(open(sha256, part)) != digest
                rm(part)
                error("Incomplete or corrupt $name. Run Caesar again to retry.")
            end
            mv(part, path; force = true)
        end
    end
    return dir
end

# ## Mapping the weights
#
# Safetensors gives each tensor a byte range, shape and dtype. Reversing the
# shape lets Julia read the contiguous storage directly. Most tensors are
# BF16. The recurrent decay and gated normalization also use Float32 tensors.
load_model(; kwargs...) = load_model(fetch_model(); kwargs...)

function load_model(dir::AbstractString; q4 = false, on_progress = Returns(nothing))
    config = JSON.parsefile(joinpath(dir, "config.json"); dicttype = Dict{String, Any})
    config["architectures"] == ["Qwen3_5ForConditionalGeneration"] &&
        config["text_config"]["hidden_size"] == 2048 || error("Expected $MODEL_ID in $dir")
    weights = Dict{String, AbstractArray}()
    open(joinpath(dir, SHARD)) do io
        ENDIAN_BOM == 0x04030201 || error("A little-endian machine is required")
        n = read(io, UInt64)
        n <= min(100_000_000, filesize(io) - 8) || error("Invalid safetensors header length")
        header = JSON.parse(String(read(io, n)))
        start = position(io)
        for (name, entry) in header
            name == "__metadata__" && continue
            T = Dict("BF16" => BFloat16, "F32" => Float32)[entry["dtype"]]
            dims = Tuple(reverse(Int.(entry["shape"])))
            lo, hi = entry["data_offsets"]
            all(>=(0), dims) && 0 <= lo <= hi <= filesize(io) - start &&
                hi - lo == sizeof(T) * prod(big.(dims); init = big(1)) || error("Invalid tensor extent for $name")
            weights[name] = Mmap.mmap(io, Array{T, length(dims)}, dims, start + lo; grow = false)
        end
    end
    m = Model(abspath(dir), config, weights)
    return q4 ? pack_decoder!(m, on_progress) : m
end
