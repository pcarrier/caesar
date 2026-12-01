# # From text to token IDs
#
# A tokenizer translates between text and the numbers Qwen uses. The file
# `tokenizer.json` contains its vocabulary and the rules for building tokens.
# There is an entry for every possible byte, so even an unfamiliar word has
# a starting point. Common groups of bytes also have entries of their own.
#
# Before splitting ordinary text, Caesar gives equivalent spellings the same
# form. For example, an `e` followed by a combining accent becomes `é`.
# This step is called Unicode normalization (NFC). Qwen’s rules then split
# the text into pieces, and the next function works on each piece in turn.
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
# Take the word `cat`. It starts as three pieces, `c`, `a` and `t`. Qwen’s
# rules give `a` + `t` priority over `c` + `a`, so the first merge leaves
# `c` and `at`. Those two can merge again. The result is one token, ID 4466.
# This repeated joining of pairs is called *byte-pair encoding* (BPE).
#
# The queue remembers which allowed pair comes first in the rules. After a
# merge, only the pairs touching the new piece need another look.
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
        # An earlier merge may have used up one of the pieces in this pair.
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
# A chat marker such as `<|im_end|>` already has its own ID. `encode` picks
# out these markers, then applies the usual rules to the text between them.
#
# Going back to text takes care because one character can span several tokens.
# For example, Qwen splits 🚲 into three tokens. The first holds two bytes
# and the others hold one each. `decode` joins the four bytes before reading
# them as a character.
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
