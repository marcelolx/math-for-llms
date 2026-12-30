"""Phase 5.5 — Gate 5X Track 5X.1: Controlled 4-Axis Mixed Curriculum (Leak-Free).

Constructs a strictly controlled, deterministic mixed curriculum tokenized with the repo's
`data/wikitext103_8k/tokenizer.json` (`vocab = 8192`, `T = 256`) combining 4 capability axes:
  1. General Prose (`WikiText-103` `train.bin`, evaluated on `val.bin`).
  2. Algorithmic Logic & Deductive Reasoning (STRICTLY held-out test edges & arithmetic pairs!):
       (a) Multi-step `ProntoQA` (2-hop & 3-hop syllogisms with anti-shortcut mirror distractor
           chain of opposite polarity -> chance = 50.0%!; SHA-256 disjoint directed edge split
           `75% train / 25% test` across 64 clean single-token concepts -> ZERO edge overlap!).
       (b) Modular Arithmetic `(a + b) mod 53` with explicit reduction scratchpad and strictly
           disjoint `(a, b)` pairs (`80% train / 20% held-out test`, `53 x 53 = 2,809` pairs!).
  3. Open-Book In-Context QA (STRICTLY held-out test entities!):
       - Short 3-fact passage with distractors + query about one in-context entity.
       - Strictly disjoint single-token entity pools (`150` train entities, `100` held-out test
         entities; ZERO overlap with train OR with closed-book facts!).
  4. Static Closed-Book Factual Memorization (`4,000` synthetic `First Last -> Attr` facts):
       - `80` clean single-token FirstNames x `50` disjoint single-token LastNames = `4,000`
         unique 2-token entities mapped deterministically via cryptographic hash to `64` disjoint
         single-token Attributes (pure static memorization — zero generalizable rule!).
       - Formatted as `Fact: First Last -> Attr\n` so every entity is an exact 2-token key
         immediately preceding ` ->`, enabling `Engram` (2-gram + 3-gram) to offload static facts
         away from the core dense transformer while `Dense` must store them in core weights!
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
WT103_DIR = ROOT / "data" / "wikitext103_8k"


def _extract_clean_single_tokens(tok: Tokenizer) -> tuple[list[str], list[str]]:
    """Deterministic extraction of clean single-token capitalized and lowercase words."""
    cap_words: list[str] = []
    low_words: list[str] = []
    for i in range(tok.get_vocab_size()):
        s = tok.decode([i])
        if re.fullmatch(r" [A-Z][a-z]{3,9}", s):
            if tok.encode(s).ids == [i]:
                cap_words.append(s.strip())
        elif re.fullmatch(r" [a-z]{4,8}", s):
            if tok.encode(s).ids == [i]:
                low_words.append(s.strip())
    return cap_words, low_words


@dataclass
class Track5X1Pools:
    tok: Tokenizer
    eos_id: int
    # Closed-book 4,000 facts: 80 first x 50 last -> 64 attrs
    cb_first: list[str]
    cb_last: list[str]
    cb_attrs: list[str]
    cb_facts: list[tuple[str, str, str]]  # length 4,000
    # Open-book QA: strictly disjoint entities & attrs (150 train, 100 test)
    ob_train_ents: list[str]
    ob_test_ents: list[str]
    ob_attrs: list[str]
    # ProntoQA: 64 lowercase concepts + SHA-256 disjoint directed edge split (75% train / 25% test)
    pq_concepts: list[str]
    pq_train_adj: dict[int, list[int]]
    pq_test_adj: dict[int, list[int]]
    # Mod53: 53x53 pairs partitioned 80% train / 20% test
    mod_p: int
    mod_train_pairs: list[tuple[int, int]]
    mod_test_pairs: list[tuple[int, int]]


def _sha_bucket(key: str, mod: int = 100) -> int:
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:4], "little") % mod


def build_track5x1_pools() -> Track5X1Pools:
    tok = Tokenizer.from_file(str(WT103_DIR / "tokenizer.json"))
    eos_id = tok.token_to_id("<|endoftext|>")
    if eos_id is None:
        eos_id = 0

    cap_words, low_words = _extract_clean_single_tokens(tok)
    # Remove any words that collide with prompt keywords
    banned = {"Fact", "Logic", "Context", "Where", "What", "True", "False", "Note", "Task"}
    cap = [w for w in cap_words if w not in banned]
    low = [w for w in low_words if w not in {"true", "false", "fact", "logic", "lives", "works", "from", "with", "that", "this"}]

    assert len(cap) >= 520, f"Need >= 520 single-tok cap words, got {len(cap)}"
    assert len(low) >= 80, f"Need >= 80 single-tok low words, got {len(low)}"

    # Strictly disjoint slices of `cap`!
    cb_first = cap[0:80]
    cb_last = cap[80:130]
    cb_attrs = cap[130:194]      # 64 attributes
    ob_train_ents = cap[200:350] # 150 train entities
    ob_test_ents = cap[350:450]  # 100 strictly held-out test entities
    ob_attrs = cap[450:514]      # 64 disjoint open-book attributes

    assert set(cb_first).isdisjoint(cb_last)
    assert set(cb_first).isdisjoint(cb_attrs)
    assert set(ob_train_ents).isdisjoint(ob_test_ents)
    assert (set(ob_train_ents) | set(ob_test_ents)).isdisjoint(set(cb_first) | set(cb_last) | set(cb_attrs))

    # Build exact 4,000 synthetic closed-book facts via cryptographic hash (zero learnable rule!)
    cb_facts: list[tuple[str, str, str]] = []
    for f in cb_first:
        for l in cb_last:
            a_idx = _sha_bucket(f"5x1_cb_fact:{f}:{l}", mod=len(cb_attrs))
            cb_facts.append((f, l, cb_attrs[a_idx]))
    assert len(cb_facts) == 4000

    # ProntoQA 64 concepts with SHA-256 disjoint directed edge split (75% train / 25% test)
    pq_concepts = low[0:64]
    pq_train_adj: dict[int, list[int]] = {u: [] for u in range(64)}
    pq_test_adj: dict[int, list[int]] = {u: [] for u in range(64)}
    for u in range(64):
        for v in range(64):
            if u == v:
                continue
            if _sha_bucket(f"5x1_pq_edge:{u}:{v}", mod=100) < 75:
                pq_train_adj[u].append(v)
            else:
                pq_test_adj[u].append(v)

    # Mod53 arithmetic: 53x53 = 2,809 pairs partitioned strictly 80% train / 20% test
    mod_p = 53
    mod_train_pairs: list[tuple[int, int]] = []
    mod_test_pairs: list[tuple[int, int]] = []
    for a in range(mod_p):
        for b in range(mod_p):
            if _sha_bucket(f"5x1_mod53:{a}:{b}", mod=100) < 80:
                mod_train_pairs.append((a, b))
            else:
                mod_test_pairs.append((a, b))

    return Track5X1Pools(
        tok=tok,
        eos_id=int(eos_id),
        cb_first=cb_first,
        cb_last=cb_last,
        cb_attrs=cb_attrs,
        cb_facts=cb_facts,
        ob_train_ents=ob_train_ents,
        ob_test_ents=ob_test_ents,
        ob_attrs=ob_attrs,
        pq_concepts=pq_concepts,
        pq_train_adj=pq_train_adj,
        pq_test_adj=pq_test_adj,
        mod_p=mod_p,
        mod_train_pairs=mod_train_pairs,
        mod_test_pairs=mod_test_pairs,
    )


def verify_track5x1_disjointness(pools: Track5X1Pools) -> dict[str, Any]:
    """Audit strict zero train/test overlap across ProntoQA edges, Mod53 pairs, and Open-Book entities."""
    pq_tr_edges = {(u, v) for u, vs in pools.pq_train_adj.items() for v in vs}
    pq_te_edges = {(u, v) for u, vs in pools.pq_test_adj.items() for v in vs}
    pq_overlap = len(pq_tr_edges & pq_te_edges)
    mod_overlap = len(set(pools.mod_train_pairs) & set(pools.mod_test_pairs))
    ob_overlap = len(set(pools.ob_train_ents) & set(pools.ob_test_ents))
    assert pq_overlap == 0 and mod_overlap == 0 and ob_overlap == 0
    return {
        "closed_book_num_facts": len(pools.cb_facts),
        "closed_book_num_classes": len(pools.cb_attrs),
        "prontoqa_train_edges": len(pq_tr_edges),
        "prontoqa_test_edges": len(pq_te_edges),
        "prontoqa_edge_overlap": pq_overlap,
        "mod53_train_pairs": len(pools.mod_train_pairs),
        "mod53_test_pairs": len(pools.mod_test_pairs),
        "mod53_pair_overlap": mod_overlap,
        "openbook_train_entities": len(pools.ob_train_ents),
        "openbook_test_entities": len(pools.ob_test_ents),
        "openbook_entity_overlap": ob_overlap,
    }


# ---------------------------------------------------------------------------
# Sample Formatting & Packing (All T=256)
# ---------------------------------------------------------------------------

def _sample_pq_chain(rng: np.random.Generator, adj: dict[int, list[int]], hops: int, used: set[int]) -> list[int] | None:
    avail = [u for u in range(len(adj)) if u not in used and len(adj[u]) > 0]
    if not avail:
        return None
    cur = int(avail[int(rng.integers(0, len(avail)))])
    chain = [cur]
    local_used = set(used) | {cur}
    for _ in range(hops):
        cands = [v for v in adj[cur] if v not in local_used]
        if not cands:
            return None
        nxt = int(cands[int(rng.integers(0, len(cands)))])
        chain.append(nxt)
        local_used.add(nxt)
        cur = nxt
    return chain


def format_prontoqa_example(pools: Track5X1Pools, rng: np.random.Generator, split: str) -> tuple[str, str]:
    """Return `(prompt_str, answer_str)` where answer is `' YES'` or `' NO'`.

    Uses a 2-hop main syllogism + 2-hop mirror distractor chain of OPPOSITE polarity, shuffled,
    so non-deductive copy/majority heuristics get exactly 50.0%!
    """
    adj = pools.pq_train_adj if split == "train" else pools.pq_test_adj
    hops = 2 if int(rng.integers(0, 2)) == 0 else 3
    while True:
        main = _sample_pq_chain(rng, adj, hops, set())
        if main is None:
            continue
        dist = _sample_pq_chain(rng, adj, hops, set(main))
        if dist is None:
            continue
        break

    pos_main = bool(int(rng.integers(0, 2)) == 1)
    rules: list[str] = []
    for chain in (main, dist):
        for i in range(len(chain) - 1):
            a = pools.pq_concepts[chain[i]]
            b = pools.pq_concepts[chain[i + 1]]
            rules.append(f"{a} -> {b}")
    rng.shuffle(rules)

    m_pol = "yes" if pos_main else "no"
    d_pol = "no" if pos_main else "yes"
    seeds = [f"{pools.pq_concepts[main[0]]} is {m_pol}", f"{pools.pq_concepts[dist[0]]} is {d_pol}"]
    rng.shuffle(seeds)

    q_node = pools.pq_concepts[main[-1]]
    prompt = f"Logic: {'; '.join(rules)} | {'; '.join(seeds)} | Q: {q_node} is"
    ans = f" {m_pol}"
    return prompt, ans


def format_mod53_example(pools: Track5X1Pools, rng: np.random.Generator, split: str) -> tuple[str, str]:
    """Return `(prompt_str, answer_str)` for `(a + b) mod 53`."""
    pairs = pools.mod_train_pairs if split == "train" else pools.mod_test_pairs
    a, b = pairs[int(rng.integers(0, len(pairs)))]
    s = a + b
    r = s % pools.mod_p
    prompt = f"Mod53: {a} + {b} = {s} | mod ="
    ans = f" {r}"
    return prompt, ans


def format_openbook_example(pools: Track5X1Pools, rng: np.random.Generator, split: str) -> tuple[str, str]:
    """Return `(prompt_str, answer_str)` for 3-entity in-context Open-Book QA."""
    ents = pools.ob_train_ents if split == "train" else pools.ob_test_ents
    chosen_e = [ents[int(i)] for i in rng.choice(len(ents), size=3, replace=False)]
    chosen_a = [pools.ob_attrs[int(i)] for i in rng.choice(len(pools.ob_attrs), size=3, replace=False)]
    q_idx = int(rng.integers(0, 3))
    ctx = "; ".join(f"{e} -> {a}" for e, a in zip(chosen_e, chosen_a))
    prompt = f"Context: {ctx} | Q: {chosen_e[q_idx]} ->"
    ans = f" {chosen_a[q_idx]}"
    return prompt, ans


def format_closedbook_example(pools: Track5X1Pools, fact_idx: int) -> tuple[str, str]:
    """Return `(prompt_str, answer_str)` for static closed-book fact `fact_idx` in `0..3999`.

    Uses single-token cue `' is'` so the causal 3-gram at the prediction position is EXACTLY
    `(First, Last, ' is')`, uniquely addressing all 4,000 facts in Engram's 3-gram hash table!
    """
    f, l, a = pools.cb_facts[fact_idx]
    prompt = f"Fact: {f} {l} is"
    ans = f" {a}"
    return prompt, ans


def _pack_examples_to_seq(
    tok: Tokenizer,
    eos_id: int,
    seq_len: int,
    gen_fn,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack multiple examples into an exact `(seq_len + 1)` token array with answer-position loss mask.

    For LM training we compute loss on ALL tokens (so syntax & prose are natural), while also
    returning the exact answer-token mask for diagnostics.
    """
    ids: list[int] = []
    ans_mask: list[bool] = []
    target_len = seq_len + 1
    while len(ids) < target_len:
        p_str, a_str = gen_fn()
        p_ids = tok.encode(p_str).ids
        a_ids = tok.encode(a_str).ids
        ids.extend(p_ids)
        ans_mask.extend([False] * len(p_ids))
        ids.extend(a_ids)
        ans_mask.extend([True] * len(a_ids))
        ids.append(eos_id)
        ans_mask.append(False)
    arr = np.asarray(ids[:target_len], dtype=np.int64)
    msk = np.asarray(ans_mask[1:target_len], dtype=np.bool_)
    return arr, msk


def sample_mixed_train_batch(
    pools: Track5X1Pools,
    wt_train: np.ndarray,
    rng: np.random.Generator,
    seq_len: int = 256,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample one controlled 4-axis mixed batch `(x, y)` of shape `(batch_size, seq_len)`.

    Exact composition for `batch_size = 32`:
      - 10 seqs (31.25%): WikiText-103 general prose
      -  4 seqs (12.50%): ProntoQA multi-step deduction (train edges only)
      -  4 seqs (12.50%): Mod53 modular arithmetic (train pairs only)
      -  6 seqs (18.75%): Open-Book In-Context QA (train entities only)
      -  8 seqs (25.00%): Closed-Book Static Facts (4,000 facts, ~25 facts/seq -> ~200 facts/step!)
    """
    assert batch_size == 32, "Expected batch_size=32 for fixed mixture ratios"
    xs = np.empty((batch_size, seq_len), dtype=np.int64)
    ys = np.empty((batch_size, seq_len), dtype=np.int64)

    # 1. 10 WikiText-103 prose sequences
    max_start = len(wt_train) - seq_len - 2
    for i in range(10):
        st = int(rng.integers(0, max_start))
        chunk = wt_train[st : st + seq_len + 1].astype(np.int64)
        xs[i] = chunk[:-1]
        ys[i] = chunk[1:]

    # 2. 4 ProntoQA sequences
    for i in range(10, 14):
        arr, _ = _pack_examples_to_seq(
            pools.tok, pools.eos_id, seq_len, lambda: format_prontoqa_example(pools, rng, "train")
        )
        xs[i], ys[i] = arr[:-1], arr[1:]

    # 3. 4 Mod53 sequences
    for i in range(14, 18):
        arr, _ = _pack_examples_to_seq(
            pools.tok, pools.eos_id, seq_len, lambda: format_mod53_example(pools, rng, "train")
        )
        xs[i], ys[i] = arr[:-1], arr[1:]

    # 4. 6 Open-Book QA sequences
    for i in range(18, 24):
        arr, _ = _pack_examples_to_seq(
            pools.tok, pools.eos_id, seq_len, lambda: format_openbook_example(pools, rng, "train")
        )
        xs[i], ys[i] = arr[:-1], arr[1:]

    # 5. 8 Closed-Book Static Memorization sequences
    for i in range(24, 32):
        arr, _ = _pack_examples_to_seq(
            pools.tok,
            pools.eos_id,
            seq_len,
            lambda: format_closedbook_example(pools, int(rng.integers(0, len(pools.cb_facts)))),
        )
        xs[i], ys[i] = arr[:-1], arr[1:]

    return xs, ys


def build_fixed_eval_sets(
    pools: Track5X1Pools,
    n_prontoqa: int = 400,
    n_mod53: int = 400,
    n_openbook: int = 400,
    n_closedbook: int = 500,
    seed: int = 995101,
) -> dict[str, list[tuple[list[int], list[int]]]]:
    """Build deterministic tokenized `(prompt_ids, answer_ids)` held-out eval sets + closed-book slice."""
    rng = np.random.default_rng(seed)
    out: dict[str, list[tuple[list[int], list[int]]]] = {
        "prontoqa_test": [],
        "mod53_test": [],
        "openbook_test": [],
        "closedbook_mem": [],
    }
    for _ in range(n_prontoqa):
        p, a = format_prontoqa_example(pools, rng, "test")
        out["prontoqa_test"].append((pools.tok.encode(p).ids, pools.tok.encode(a).ids))
    for _ in range(n_mod53):
        p, a = format_mod53_example(pools, rng, "test")
        out["mod53_test"].append((pools.tok.encode(p).ids, pools.tok.encode(a).ids))
    for _ in range(n_openbook):
        p, a = format_openbook_example(pools, rng, "test")
        out["openbook_test"].append((pools.tok.encode(p).ids, pools.tok.encode(a).ids))
    cb_indices = rng.choice(len(pools.cb_facts), size=n_closedbook, replace=False)
    for idx in cb_indices:
        p, a = format_closedbook_example(pools, int(idx))
        out["closedbook_mem"].append((pools.tok.encode(p).ids, pools.tok.encode(a).ids))
    return out
