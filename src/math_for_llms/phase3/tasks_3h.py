"""Phase 3 — Gate 3H Leak-Free Multi-Chunk Episodic Memory Benchmark (`tasks_3h.py`).

Generates completely fresh random episodic entity-attribute bindings and 6-token verbatim codes
per episode, with ZERO window leakage between evicted chunks and query windows and ZERO
tag shortcuts on fact overwrites or local-vs-evicted read gating.

Token Layout (`VOCAB_SIZE = 512`, exact multiple of 128 for W4A8/RS1/E8):
  0..15   : Special / structural / relation tokens
  16..143 : Entity IDs (128 distinct entities; freshly bound uniformly at random EVERY episode
            so static memorization has mathematically 0.000 bits mutual information!)
  144..175: City values (32 tokens -> 1/32 = 3.125% chance)
  176..207: Org values  (32 tokens -> 1/32 = 3.125% chance)
  208..239: Role values (32 tokens -> 1/32 = 3.125% chance)
  240..255: Verbatim hex digits (16 tokens -> 16^6 = 16,777,216 distinct 6-token codes)
  256..511: Narrative filler / distractor tokens (256 tokens)

Strict Scientific Guardrails:
  1. Zero tag-cheat on fact overwrites: Both initial facts AND later-chunk updates use the
     EXACT SAME `[FACT_TAG, ent, rel, val]` syntax! Only temporal order across evicted chunks
     determines which fact is current — preventing additive models from cheating by weighting
     a special `UPDATE` tag higher than `FACT_TAG`.
  2. Zero tag-cheat on read gating: Both evicted gist queries AND local in-window queries use
     the EXACT SAME `[BOS, FACT_TAG, loc_e, loc_rel, loc_v, SEP, Q_FACT, q_e, q_rel]` template
     (`Lp = 9`)! The read gate must detect from context whether `q_e == loc_e` (local) or
     `q_e != loc_e` (evicted).
  3. Zero cross-query elimination shortcut (closing Gate 3C REVIEW_3C.md H1): Every query runs
     in its own isolated sequence with zero cross-query attention.
  4. Zero window leakage (`0.00`): Evicted chunks are completely discarded after writing to the
     external store. For every evicted gist query, `loc_e != q_e` and `loc_v not in {tgt, stale}`.
     For every verbatim code query, zero hex digits (`240..255`) appear in the query prefix.
  5. Built-in key-derangement counterfactual generator (`derange_chunk_entities`) to prove
     genuine `entity -> value` associative binding on every trained checkpoint!
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Vocabulary constants (V = 512)
# ---------------------------------------------------------------------------
VOCAB_SIZE = 512

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
SEP_ID = 3
REL_CITY = 4
REL_ORG = 5
REL_ROLE = 6
REL_CODE = 8
Q_FACT = 9
Q_CODE = 10
FACT_TAG = 12

ENT_START, ENT_SIZE = 16, 128        # 16..143
CITY_START, VAL_SIZE = 144, 32       # 144..175
ORG_START = 176                      # 176..207
ROLE_START = 208                     # 208..239
DIGIT_START, DIGIT_SIZE = 240, 16    # 240..255
FILL_START, FILL_SIZE = 256, 256     # 256..511

REL_IDS = (REL_CITY, REL_ORG, REL_ROLE)
REL_VALUE_RANGES = {
    REL_CITY: (CITY_START, VAL_SIZE),
    REL_ORG: (ORG_START, VAL_SIZE),
    REL_ROLE: (ROLE_START, VAL_SIZE),
}

CODE_LEN = 6
CHUNK_LEN = 64
QUERY_PREFIX_LEN = 9    # [BOS, FACT_TAG, le, lrel, lv, SEP, Q_FACT, qe, qrel] or [..., PAD, Q_CODE, qe]

QTYPE_GIST_STATIC = 0
QTYPE_GIST_OVERWRITE = 1
QTYPE_VERBATIM_CODE = 2
QTYPE_LOCAL_NOMEM = 3

QTYPE_NAMES = {
    QTYPE_GIST_STATIC: "gist_static",
    QTYPE_GIST_OVERWRITE: "gist_overwrite",
    QTYPE_VERBATIM_CODE: "verbatim_code",
    QTYPE_LOCAL_NOMEM: "local_nomem",
}

DEFAULT_QUERY_MIX = (
    QTYPE_GIST_STATIC,
    QTYPE_GIST_STATIC,
    QTYPE_GIST_OVERWRITE,
    QTYPE_GIST_OVERWRITE,
    QTYPE_VERBATIM_CODE,
    QTYPE_LOCAL_NOMEM,
)


@dataclass
class EpisodeBatch:
    chunks: np.ndarray            # (B, N_chunks, CHUNK_LEN) int64
    q_prefix: np.ndarray          # (B, Q, QUERY_PREFIX_LEN) int64
    q_ans_in: np.ndarray          # (B, Q, CODE_LEN) int64
    q_targets: np.ndarray         # (B, Q, CODE_LEN) int64 (-100 for ignored pos)
    q_target_len: np.ndarray      # (B, Q) int64 (1 for gist/local, 6 for verbatim)
    q_type: np.ndarray            # (B, Q) int64
    q_needs_mem: np.ndarray       # (B, Q) float32 (1.0 evicted, 0.0 local)
    q_stale_target: np.ndarray    # (B, Q) int64 (old_val for overwrite queries, else -1)
    q_key_tokens: np.ndarray      # (B, Q, 2) int64 (REL_CODE, ent) for verbatim O(1) lookup


def _pack_chunk(records: list[list[int]], chunk_len: int, rng: np.random.Generator) -> np.ndarray:
    rec_order = list(records)
    rng.shuffle(rec_order)
    used = sum(len(r) for r in rec_order)
    rem = chunk_len - used
    if rem < 0:
        raise ValueError(f"Chunk overflow: {used} > {chunk_len}")
    n_gaps = len(rec_order) + 1
    if rem > 0:
        cuts = np.sort(rng.integers(0, rem + 1, size=n_gaps - 1))
        gap_lens = np.diff(np.concatenate(([0], cuts, [rem])))
    else:
        gap_lens = np.zeros(n_gaps, dtype=np.int64)

    tokens: list[int] = []
    for i, rec in enumerate(rec_order):
        g = int(gap_lens[i])
        if g > 0:
            tokens.extend(rng.integers(FILL_START, FILL_START + FILL_SIZE, size=g).tolist())
        tokens.extend(rec)
    g_last = int(gap_lens[-1])
    if g_last > 0:
        tokens.extend(rng.integers(FILL_START, FILL_START + FILL_SIZE, size=g_last).tolist())
    assert len(tokens) == chunk_len
    return np.asarray(tokens, dtype=np.int64)


def _sample_distinct_val(start: int, size: int, exclude: set[int], rng: np.random.Generator) -> int:
    while True:
        v = int(rng.integers(start, start + size))
        if v not in exclude:
            return v


def generate_episode_batch(
    batch_size: int,
    n_chunks: int,
    split: str,
    rng: np.random.Generator,
    query_mix: tuple[int, ...] = DEFAULT_QUERY_MIX,
    entities_per_chunk: int = 2,
) -> EpisodeBatch:
    """Generate leak-free multi-chunk episodic memory episodes.

    Each chunk (`64` tokens) contains:
      - `entities_per_chunk = 2` fresh entities, each with 2 gist triples (`[FACT_TAG, e, rel, v]`,
        4 tok x 2 = 8 tok) + 1 verbatim 6-token code (`[REL_CODE, e, d0..d5]`, 8 tok) = 32 tok.
      - For every chunk `c >= 1`, `2` previously introduced entities receive a fact overwrite using
        the IDENTICAL `[FACT_TAG, e, rel, new_v]` syntax (8 tok -> 40 tok used, 24 random filler
        tokens interleaved at random gaps).
    """
    _ = split  # Every episode draws fresh uniform random bindings -> 0.000 bits train/eval mutual info
    n_evicted = n_chunks * entities_per_chunk
    n_queries = len(query_mix)

    chunks_out = np.zeros((batch_size, n_chunks, CHUNK_LEN), dtype=np.int64)
    q_prefix_out = np.zeros((batch_size, n_queries, QUERY_PREFIX_LEN), dtype=np.int64)
    q_ans_in_out = np.full((batch_size, n_queries, CODE_LEN), PAD_ID, dtype=np.int64)
    q_targets_out = np.full((batch_size, n_queries, CODE_LEN), -100, dtype=np.int64)
    q_tlen_out = np.zeros((batch_size, n_queries), dtype=np.int64)
    q_type_out = np.zeros((batch_size, n_queries), dtype=np.int64)
    q_needs_mem_out = np.zeros((batch_size, n_queries), dtype=np.float32)
    q_stale_out = np.full((batch_size, n_queries), -1, dtype=np.int64)
    q_key_out = np.zeros((batch_size, n_queries, 2), dtype=np.int64)

    all_ents = np.arange(ENT_START, ENT_START + ENT_SIZE, dtype=np.int64)

    for b in range(batch_size):
        picked = rng.choice(all_ents, size=n_evicted + n_queries, replace=False)
        evicted_ents = picked[:n_evicted].tolist()
        local_ents = picked[n_evicted:].tolist()

        attrs: dict[tuple[int, int], int] = {}
        codes: dict[int, list[int]] = {}
        overwritten_records: list[tuple[int, int, int, int]] = []
        overwritten_keys: set[tuple[int, int]] = set()

        for c in range(n_chunks):
            recs: list[list[int]] = []
            # 1. Introduce fresh entities with 2 gist relations + 1 6-token verbatim code
            for j in range(entities_per_chunk):
                e = int(evicted_ents[c * entities_per_chunk + j])
                # Choose 2 distinct relations out of 3 (or always CITY + ORG/ROLE)
                rels_for_e = (REL_CITY, REL_ORG) if (j % 2 == 0) else (REL_CITY, REL_ROLE)
                for rel in rels_for_e:
                    s, n = REL_VALUE_RANGES[rel]
                    v = int(rng.integers(s, s + n))
                    attrs[(e, rel)] = v
                    recs.append([FACT_TAG, e, rel, v])
                code = rng.integers(DIGIT_START, DIGIT_START + DIGIT_SIZE, size=CODE_LEN).tolist()
                codes[e] = code
                recs.append([REL_CODE, e] + code)

            # 2. For c >= 1, overwrite 2 existing facts using IDENTICAL [FACT_TAG, e, rel, new_v] syntax!
            if c >= 1:
                existing_keys = list(attrs.keys())
                # Only update entities introduced in STRICTLY earlier chunks (< c)
                earlier_ents = set(evicted_ents[: c * entities_per_chunk])
                upd_pool = [k for k in existing_keys if k[0] in earlier_ents]
                n_upd = min(2, len(upd_pool))
                upd_idx = rng.choice(len(upd_pool), size=n_upd, replace=False)
                for ui in upd_idx:
                    ue, rel = upd_pool[int(ui)]
                    s, n = REL_VALUE_RANGES[rel]
                    old_v = attrs[(ue, rel)]
                    new_v = _sample_distinct_val(s, n, {old_v}, rng)
                    attrs[(ue, rel)] = new_v
                    # IDENTICAL FACT_TAG syntax — zero tag-weight shortcut!
                    recs.append([FACT_TAG, ue, rel, new_v])
                    overwritten_keys.add((ue, rel))
                    overwritten_records = [r for r in overwritten_records if not (r[0] == ue and r[1] == rel)]
                    overwritten_records.append((ue, rel, new_v, old_v))

            chunks_out[b, c] = _pack_chunk(recs, CHUNK_LEN, rng)

        static_candidates = [(e, r, v) for (e, r), v in attrs.items() if (e, r) not in overwritten_keys]

        for qi, qt in enumerate(query_mix):
            le = int(local_ents[qi])
            q_type_out[b, qi] = qt

            if qt == QTYPE_GIST_STATIC:
                e, rel, tgt = static_candidates[int(rng.integers(0, len(static_candidates)))]
                s, n = REL_VALUE_RANGES[rel]
                lv = _sample_distinct_val(s, n, {tgt}, rng)
                q_prefix_out[b, qi] = [BOS_ID, FACT_TAG, le, rel, lv, SEP_ID, Q_FACT, e, rel]
                q_ans_in_out[b, qi, 0] = tgt
                q_targets_out[b, qi, 0] = tgt
                q_tlen_out[b, qi] = 1
                q_needs_mem_out[b, qi] = 1.0
                q_key_out[b, qi] = [rel, e]

            elif qt == QTYPE_GIST_OVERWRITE:
                e, rel, new_v, old_v = overwritten_records[int(rng.integers(0, len(overwritten_records)))]
                s, n = REL_VALUE_RANGES[rel]
                lv = _sample_distinct_val(s, n, {new_v, old_v}, rng)
                q_prefix_out[b, qi] = [BOS_ID, FACT_TAG, le, rel, lv, SEP_ID, Q_FACT, e, rel]
                q_ans_in_out[b, qi, 0] = new_v
                q_targets_out[b, qi, 0] = new_v
                q_tlen_out[b, qi] = 1
                q_needs_mem_out[b, qi] = 1.0
                q_stale_out[b, qi] = old_v
                q_key_out[b, qi] = [rel, e]

            elif qt == QTYPE_VERBATIM_CODE:
                e = int(evicted_ents[int(rng.integers(0, n_evicted))])
                code = codes[e]
                rel_d = REL_CITY
                s, n = REL_VALUE_RANGES[rel_d]
                lv = int(rng.integers(s, s + n))
                q_prefix_out[b, qi] = [BOS_ID, FACT_TAG, le, rel_d, lv, SEP_ID, PAD_ID, Q_CODE, e]
                q_ans_in_out[b, qi] = code
                q_targets_out[b, qi] = code
                q_tlen_out[b, qi] = CODE_LEN
                q_needs_mem_out[b, qi] = 1.0
                q_key_out[b, qi] = [REL_CODE, e]

            elif qt == QTYPE_LOCAL_NOMEM:
                rel = int(REL_IDS[int(rng.integers(0, len(REL_IDS)))])
                s, n = REL_VALUE_RANGES[rel]
                lv = int(rng.integers(s, s + n))
                # IDENTICAL Q_FACT prompt template as evicted queries!
                q_prefix_out[b, qi] = [BOS_ID, FACT_TAG, le, rel, lv, SEP_ID, Q_FACT, le, rel]
                q_ans_in_out[b, qi, 0] = lv
                q_targets_out[b, qi, 0] = lv
                q_tlen_out[b, qi] = 1
                q_needs_mem_out[b, qi] = 0.0
                q_key_out[b, qi] = [rel, le]
            else:
                raise ValueError(f"Unknown query type: {qt}")

    return EpisodeBatch(
        chunks=chunks_out,
        q_prefix=q_prefix_out,
        q_ans_in=q_ans_in_out,
        q_targets=q_targets_out,
        q_target_len=q_tlen_out,
        q_type=q_type_out,
        q_needs_mem=q_needs_mem_out,
        q_stale_target=q_stale_out,
        q_key_tokens=q_key_out,
    )


def generate_mixed_rl_episode_batch(
    batch_size: int,
    n_chunks: int,
    split: str,
    rng: np.random.Generator,
    k_turns: int = 6,
) -> EpisodeBatch:
    """Generate 3H.2 mixed read-gate RL episodes with K randomly shuffled evicted + local turns.

    ALL K turns share the IDENTICAL `Q_FACT` template (zero tag shortcut!). Exactly half
    require evicted memory (mix of static & overwrite) and half are local-only, randomly
    permuted per episode so position carries zero mutual information with `needs_mem`.
    """
    n_mem = k_turns // 2
    n_loc = k_turns - n_mem
    mem_types = ([QTYPE_GIST_STATIC, QTYPE_GIST_OVERWRITE] * ((n_mem + 1) // 2))[:n_mem]
    base_mix = tuple(mem_types + [QTYPE_LOCAL_NOMEM] * n_loc)
    batch = generate_episode_batch(
        batch_size=batch_size,
        n_chunks=n_chunks,
        split=split,
        rng=rng,
        query_mix=base_mix,
    )
    for b in range(batch_size):
        perm = rng.permutation(k_turns)
        batch.q_prefix[b] = batch.q_prefix[b, perm]
        batch.q_ans_in[b] = batch.q_ans_in[b, perm]
        batch.q_targets[b] = batch.q_targets[b, perm]
        batch.q_target_len[b] = batch.q_target_len[b, perm]
        batch.q_type[b] = batch.q_type[b, perm]
        batch.q_needs_mem[b] = batch.q_needs_mem[b, perm]
        batch.q_stale_target[b] = batch.q_stale_target[b, perm]
        batch.q_key_tokens[b] = batch.q_key_tokens[b, perm]
    return batch


def derange_chunk_entities(chunks: np.ndarray) -> np.ndarray:
    """Cyclic entity-ID derangement inside evicted chunks (Gate 3C REVIEW_3C.md H1 counterfactual!).

    Shifts every entity token `e in [ENT_START, ENT_START + ENT_SIZE)` to
    `ENT_START + ((e - ENT_START + 1) % ENT_SIZE)` while keeping all values, relations,
    and filler tokens identical! If a model truly binds `entity -> value`, accuracy MUST
    collapse to ~3.1% chance under deranged chunks.
    """
    out = chunks.copy()
    mask = (out >= ENT_START) & (out < ENT_START + ENT_SIZE)
    out[mask] = ENT_START + ((out[mask] - ENT_START + 1) % ENT_SIZE)
    return out


def batch_to_tensors(batch: EpisodeBatch, device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "chunks": torch.from_numpy(batch.chunks).to(device, non_blocking=True),
        "q_prefix": torch.from_numpy(batch.q_prefix).to(device, non_blocking=True),
        "q_ans_in": torch.from_numpy(batch.q_ans_in).to(device, non_blocking=True),
        "q_targets": torch.from_numpy(batch.q_targets).to(device, non_blocking=True),
        "q_target_len": torch.from_numpy(batch.q_target_len).to(device, non_blocking=True),
        "q_type": torch.from_numpy(batch.q_type).to(device, non_blocking=True),
        "q_needs_mem": torch.from_numpy(batch.q_needs_mem).to(device, non_blocking=True),
        "q_stale_target": torch.from_numpy(batch.q_stale_target).to(device, non_blocking=True),
        "q_key_tokens": torch.from_numpy(batch.q_key_tokens).to(device, non_blocking=True),
    }


def audit_zero_window_leakage(batch: EpisodeBatch) -> dict[str, float | int]:
    """Programmatically verify ZERO token leakage between evicted chunks and query windows."""
    B, Q, _ = batch.q_prefix.shape
    gist_target_leaks = 0
    gist_total = 0
    ent_collisions = 0
    code_digit_leaks = 0
    code_total = 0
    local_missing = 0
    local_total = 0

    for b in range(B):
        for q in range(Q):
            qt = int(batch.q_type[b, q])
            pref = batch.q_prefix[b, q].tolist()
            local_ent = pref[2]

            if qt in (QTYPE_GIST_STATIC, QTYPE_GIST_OVERWRITE):
                gist_total += 1
                query_ent = pref[7]
                tgt = int(batch.q_targets[b, q, 0])
                stale = int(batch.q_stale_target[b, q])
                if tgt in pref or (stale != -1 and stale in pref):
                    gist_target_leaks += 1
                if query_ent == local_ent:
                    ent_collisions += 1
            elif qt == QTYPE_VERBATIM_CODE:
                code_total += 1
                query_ent = pref[8]
                if query_ent == local_ent:
                    ent_collisions += 1
                if any(DIGIT_START <= t < DIGIT_START + DIGIT_SIZE for t in pref):
                    code_digit_leaks += 1
            elif qt == QTYPE_LOCAL_NOMEM:
                local_total += 1
                tgt = int(batch.q_targets[b, q, 0])
                if tgt not in pref:
                    local_missing += 1

    total_leaks = gist_target_leaks + ent_collisions + code_digit_leaks + local_missing
    return {
        "gist_target_in_window_leaks": gist_target_leaks,
        "gist_queries_checked": gist_total,
        "evicted_local_entity_collisions": ent_collisions,
        "code_digit_in_window_leaks": code_digit_leaks,
        "code_queries_checked": code_total,
        "local_target_missing": local_missing,
        "local_queries_checked": local_total,
        "total_leak_count": total_leaks,
        "window_leak_rate": float(total_leaks) / max(1, B * Q),
    }
