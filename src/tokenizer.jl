# # From text to token IDs
#
# Qwen first normalizes ordinary text to NFC, splits it with the checkpoint's
# Unicode expression, then applies byte-level BPE to each piece. Every UTF-8
# byte has a vocabulary entry. IDs stay zero-based in the public API.
struct Tokenizer
    vocab::Dict{String, Int}
    pieces::Dict{Int, Vector{UInt8}}
    merges::Dict{Tuple{Int, Int}, Tuple{Int, Int}}
    added::Regex
    special_ids::Set{Int}
    split_pattern::Regex
    byte_ids::Vector{Int}
end

function Tokenizer(dir::AbstractString)
    t = JSON.parsefile(joinpath(dir, "tokenizer.json"))
    model = t["model"]
    vocab = Dict{String, Int}(model["vocab"])
    visible = vcat(33:126, 161:172, 174:255)
    others = setdiff(0:255, visible)
    alphabet = Dict(zip(vcat(visible, others), Char.(vcat(visible, 256:(255 + length(others))))))
    byte_for = Dict(ch => UInt8(b) for (b, ch) in alphabet)
    pieces = Dict(id => [byte_for[ch] for ch in piece] for (piece, id) in vocab)
    merges = Dict(
        (vocab[a], vocab[b]) => (rank, vocab[a * b])
            for (rank, pair) in enumerate(model["merges"]) for (a, b) in (split(pair, ' '),)
    )
    added = t["added_tokens"]
    for token in added
        vocab[token["content"]] = token["id"]
        pieces[token["id"]] = collect(codeunits(token["content"]))
    end
    markers = sort([a["content"] for a in added]; by = length, rev = true)
    pattern = Regex(join(("\\Q" * s * "\\E" for s in markers), "|"))
    specials = Set(Int(a["id"]) for a in added if a["special"])
    splitter = t["pre_tokenizer"]["pretokenizers"][1]["pattern"]["Regex"]
    return Tokenizer(vocab, pieces, merges, pattern, specials, Regex(splitter), [vocab[string(alphabet[b])] for b in 0:255])
end
Tokenizer(m::Model) = Tokenizer(m.dir)

# ## Merging adjacent pieces
#
# Merge the lowest-ranked eligible pair first, breaking ties from the left.
# After a merge only its two neighbors acquire new candidates. The heap
# keeps long pieces from requiring repeated full scans.
function merge_pieces(t, text)
    ids = [t.byte_ids[Int(b) + 1] for b in codeunits(text)]
    n = length(ids)
    n < 2 && return ids
    prev, next = collect(0:(n - 1)), collect(2:(n + 1))
    queue = BinaryMinHeap{Tuple{Int, Int, Int}}()
    function candidate(i)
        return if 1 <= i <= n && next[i] <= n
            merge = get(t.merges, (ids[i], ids[next[i]]), nothing)
            isnothing(merge) || push!(queue, (first(merge), i, last(merge)))
        end
    end
    foreach(candidate, 1:(n - 1))
    while !isempty(queue)
        rank, i, combined = pop!(queue)
        j = next[i]
        (ids[i] < 0 || j > n) && continue
        get(t.merges, (ids[i], ids[j]), nothing) == (rank, combined) || continue
        ids[i], ids[j], next[i] = combined, -1, next[j]
        next[i] <= n && (prev[next[i]] = i)
        candidate(prev[i])
        candidate(i)
    end
    return filter(>=(0), ids)
end

# ## Crossing token boundaries
#
# Match added markers before normalizing ordinary spans. On decoding,
# concatenate the bytes before interpreting UTF-8, since a character can
# cross token boundaries. The model's padded vocabulary has some unused IDs.
function encode(t::Tokenizer, text::AbstractString)
    ids = Int[]
    function ordinary(span)
        for part in eachmatch(t.split_pattern, Unicode.normalize(span, :NFC))
            append!(ids, merge_pieces(t, part.match))
        end
        return
    end
    cursor = firstindex(text)
    for marker in eachmatch(t.added, text)
        ordinary(SubString(text, cursor, prevind(text, marker.offset)))
        push!(ids, t.vocab[marker.match])
        cursor = marker.offset + ncodeunits(marker.match)
    end
    ordinary(SubString(text, cursor))
    return ids
end

function decode(t::Tokenizer, ids; skip_special = true)
    bytes = UInt8[]
    for id in ids
        skip_special && id in t.special_ids && continue
        haskey(t.pieces, id) && append!(bytes, t.pieces[id])
    end
    return decode_bytes(bytes)
end

function decode_bytes(bytes)
    raw = String(bytes)
    return isvalid(raw) ? raw : join(isvalid(ch) ? ch : '�' for ch in raw)
end
