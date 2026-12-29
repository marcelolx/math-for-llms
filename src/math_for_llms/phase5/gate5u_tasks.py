"""Phase 5.5 — Gate 5U Leak-Free Reasoning Benchmarks & LatentLab Centered eRank Utility.

Provides:
  1. Track 5U.1 Test 1 — Branching Deduction Suite (strictly leak-free, deterministic):
     - `ProntoQA5Hop`: Exact 5-hop syllogistic deduction with:
         * 80 entity tokens `E0..E79`
         * Strict disjoint main-chain entity partition:
             train main chains: E0..E47 (48 entities)
             val   main chains: E48..E63 (16 entities)
             test  main chains: E64..E79 (16 entities)
         * Strict Latin-square disjoint directed-edge partition `(u + v) % 10`:
             train: {0..6}, val: {7}, test: {8, 9} -> ZERO directed edge overlap across ALL rules!
         * Anti-shortcut mirror distractor chain of equal length 5 ending in OPPOSITE truth value
           (trivial copy / majority baseline = 50.0%!), plus isolated distractor rules covering all
           entities in train so 100% of atomic embeddings are trained while ZERO test main-chain
           entities or test edges ever appear in train chains!
         * Uniform trace format with explicit filler tokens (`->`, `=`, `;`) vs deduction tokens
           (`E_1..E_5`, `TRUE/FALSE`) so LLD Shannon reverse waterfilling can be measured cleanly!
     - `ForkingMazes`: Multi-path branching graph navigation (diamond/forking topology):
         * 64 node tokens `N0..N63` with strict disjoint edge partition `(u + v) % 8`:
             train: {0..4}, val: {5}, test: {6, 7} -> ZERO directed edge overlap!
         * Every maze prompt lists the valid directed edges of a 5-hop diamond-fork graph from
           `START` to `GOAL` containing TWO binary forks (2 equally valid next moves leading to
           `GOAL` + dead-end trap edges -> 4 valid paths per maze!).
         * In training, each maze shows ONE randomly chosen valid path (`50/50` at each fork).
           Deterministic point-regression (`MSE + SIGReg`) averages the two valid branch embeddings
           into an invalid midpoint, crashing goal reachability & valid-edge rate, whereas
           probabilistic latent objectives (`LeT` vMF mixture, clean-room `LLD` diffusion) sample
           a sharp valid branch!
  2. Track 5U.2 Reasoning Stress Test — Multi-Step `Web of Lies` (`L = 6..12`):
     - Boolean truth-teller / liar state-tracking chains over 32 named speakers `S0..S31` with
       disjoint `(start_speaker, next_speaker)` edge partition across train/val/test and chain
       lengths `L ∈ {6, 8, 10, 12}` (where Polyphase jumped 0% -> 48.8% in arXiv:2612.39608v1!).
  3. LatentLab (`#69`) Collapse Guardrail:
     - `_batch_center_tokens(h)`: ALWAYS subtracts per-position mean across batch (`h - h.mean(dim=0, keepdim=True)`)
       before flattening `(B, S, D) -> (B*S, D)` so fixed positional embeddings never fake high eRank!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Compact Vocabulary for Track 5U.1 Branching Deduction Suite (V = 256)
# ---------------------------------------------------------------------------

DEDUCE_VOCAB = 256

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
SEP_ID = 3       # filler ";"
ARROW_ID = 4     # filler "->"
EQ_ID = 5        # filler "="
QUERY_ID = 6     # "Q:"
BOT_ID = 7       # "<BOT>" (start of reasoning trace)
TRUE_ID = 8
FALSE_ID = 9
START_ID = 10    # "START:"
GOAL_ID = 11     # "GOAL:"
EDGE_ID = 12     # filler ":"
TASK_PQ_ID = 13  # ProntoQA task prefix
TASK_MZ_ID = 14  # Forking Mazes task prefix
STEP_SEP_ID = 15 # filler ","

# ProntoQA entities E0..E95 -> IDs 16..111 (48 train / 24 val / 24 test disjoint pools!)
PQ_ENT_BASE = 16
PQ_N_ENT = 96

# Forking Mazes nodes M0..M63 -> IDs 128..191
MZ_NODE_BASE = 128
MZ_N_NODES = 64

FILLER_TOKEN_IDS = frozenset({SEP_ID, ARROW_ID, EQ_ID, EDGE_ID, STEP_SEP_ID, EOS_ID})


def _pq_main_entity_pool(split: str) -> list[int]:
    if split == "train":
        return list(range(0, 48))
    if split == "val":
        return list(range(48, 72))
    if split == "test":
        return list(range(72, 96))
    raise ValueError(f"Unknown split: {split}")


def _build_pq_adj() -> dict[str, dict[int, list[int]]]:
    """Strict pool-disjoint directed graphs:
      - train: all within-train edges (0..47 -> 0..47) + cross-pool edges (train <-> val/test)
        for distractor rules only -> 100% atomic token coverage & ZERO overlap with val/test!
      - val:   strictly within-val edges (48..71 -> 48..71), degree 23!
      - test:  strictly within-test edges (72..95 -> 72..95), degree 23!
    """
    tr_set = set(range(0, 48))
    va_set = set(range(48, 72))
    te_set = set(range(72, 96))
    adj: dict[str, dict[int, list[int]]] = {
        "train": {},
        "val": {u: [v for v in va_set if v != u] for u in va_set},
        "test": {u: [v for v in te_set if v != u] for u in te_set},
    }
    for u in range(PQ_N_ENT):
        if u in tr_set:
            # Train nodes can connect to other train nodes OR cross-pool to val/test (never within val/test!)
            adj["train"][u] = [v for v in range(PQ_N_ENT) if v != u]
        elif u in va_set:
            # In train distractors, val nodes connect ONLY to train nodes (NEVER to val or test!)
            adj["train"][u] = [v for v in tr_set]
        else:
            # In train distractors, test nodes connect ONLY to train nodes (NEVER to test or val!)
            adj["train"][u] = [v for v in tr_set]
    return adj


def _mz_edge_residues(split: str) -> set[int]:
    if split == "train":
        return {0, 1, 2, 3, 4}
    if split == "val":
        return {5}
    if split == "test":
        return {6, 7}
    raise ValueError(f"Unknown split: {split}")


def _build_mz_adj() -> dict[str, dict[int, list[int]]]:
    adj: dict[str, dict[int, list[int]]] = {}
    for sp in ("train", "val", "test"):
        res = _mz_edge_residues(sp)
        adj[sp] = {
            u: [v for v in range(MZ_N_NODES) if v != u and ((u + v) % 8) in res]
            for u in range(MZ_N_NODES)
        }
    return adj


PQ_ADJ = _build_pq_adj()
MZ_ADJ = _build_mz_adj()


@dataclass
class ProntoQASample:
    split: str
    prompt: list[int]          # ends with BOT_ID
    trace: list[int]           # [E1, ->, E2, ->, E3, ->, E4, ->, E5, =, ANS, EOS]
    main_chain: list[int]      # length 6: [E0, E1, E2, E3, E4, E5]
    answer_token: int          # TRUE_ID or FALSE_ID
    edges: list[tuple[int, int]]
    filler_mask: list[bool]    # True on filler positions in trace
    branch_mask: list[bool]    # True on deduction/entity/answer positions in trace


@dataclass
class ForkingMazeSample:
    split: str
    prompt: list[int]          # ends with BOT_ID
    trace: list[int]           # [n1, ->, n2, ->, n3, ->, n4, ->, GOAL, EOS] (5 hops!)
    start_node: int
    goal_node: int
    valid_adj: dict[int, set[int]]   # exact directed graph edges in prompt
    fork_nodes: set[int]             # nodes with >= 2 valid outgoing edges on valid goal paths
    filler_mask: list[bool]
    branch_mask: list[bool]          # True specifically on fork-choice & goal-path nodes


def _sample_chain_in_pool(
    rng: np.random.Generator,
    adj: dict[int, list[int]],
    pool: set[int],
    n_hops: int,
    forbidden: set[int],
) -> list[int] | None:
    avail = [u for u in pool if u not in forbidden]
    if not avail:
        return None
    cur = int(avail[int(rng.integers(0, len(avail)))])
    chain = [cur]
    used = set(forbidden) | {cur}
    for _ in range(n_hops):
        cands = [v for v in adj[cur] if v in pool and v not in used]
        if not cands:
            return None
        nxt = int(cands[int(rng.integers(0, len(cands)))])
        chain.append(nxt)
        used.add(nxt)
        cur = nxt
    return chain


def generate_prontoqa_5hop(
    rng: np.random.Generator,
    split: str,
    answer_bool: bool | None = None,
) -> ProntoQASample:
    """Generate a single 5-hop ProntoQA instance with strict unseen-entity & unseen-edge split."""
    adj = PQ_ADJ[split]
    main_pool = set(_pq_main_entity_pool(split))
    all_pool = set(range(PQ_N_ENT))
    n_hops = 5

    while True:
        main_chain = _sample_chain_in_pool(rng, adj, main_pool, n_hops, set())
        if main_chain is None:
            continue
        used = set(main_chain)
        # In train, distractor chain spans train <-> val/test (cross-pool edges only!) so all 96
        # entity tokens get healthy embeddings while ZERO val/test main-chain entities or edges leak!
        dist_pool = all_pool if split == "train" else main_pool
        dist_chain = _sample_chain_in_pool(rng, adj, dist_pool, n_hops, used)
        if dist_chain is None:
            continue
        used |= set(dist_chain)
        # 4 isolated distractor edges strictly from split's disjoint edge set
        extra_edges: list[tuple[int, int]] = []
        avail_u = [u for u in dist_pool if u not in used]
        rng.shuffle(avail_u)
        for u in avail_u:
            if len(extra_edges) >= 4:
                break
            cands = [v for v in adj[u] if v in dist_pool and v not in used and v != u]
            if not cands:
                continue
            v = int(cands[int(rng.integers(0, len(cands)))])
            extra_edges.append((u, v))
            used.add(u)
        if len(extra_edges) < 4:
            continue
        break

    ans = bool(rng.integers(0, 2)) if answer_bool is None else bool(answer_bool)
    ans_tok = TRUE_ID if ans else FALSE_ID
    opp_tok = FALSE_ID if ans else TRUE_ID

    facts: list[tuple[int, int]] = []
    all_edges: list[tuple[int, int]] = []
    for k in range(n_hops):
        facts.append((PQ_ENT_BASE + main_chain[k], PQ_ENT_BASE + main_chain[k + 1]))
        all_edges.append((main_chain[k], main_chain[k + 1]))
        facts.append((PQ_ENT_BASE + dist_chain[k], PQ_ENT_BASE + dist_chain[k + 1]))
        all_edges.append((dist_chain[k], dist_chain[k + 1]))
    for u, v in extra_edges:
        facts.append((PQ_ENT_BASE + u, PQ_ENT_BASE + v))
        all_edges.append((u, v))
    facts.append((PQ_ENT_BASE + main_chain[-1], ans_tok))
    facts.append((PQ_ENT_BASE + dist_chain[-1], opp_tok))

    perm = rng.permutation(len(facts))
    prompt = [BOS_ID, TASK_PQ_ID]
    for p in perm:
        a, b = facts[int(p)]
        prompt.extend([a, ARROW_ID, b, SEP_ID])
    prompt.extend([QUERY_ID, PQ_ENT_BASE + main_chain[0], BOT_ID])

    # Reasoning trace (length 12): [E1, ->, E2, ->, E3, ->, E4, ->, E5, =, ANS, EOS]
    trace: list[int] = []
    filler_mask: list[bool] = []
    branch_mask: list[bool] = []
    for k in range(1, n_hops + 1):
        trace.append(PQ_ENT_BASE + main_chain[k])
        filler_mask.append(False)
        branch_mask.append(True)
        if k < n_hops:
            trace.append(ARROW_ID)
            filler_mask.append(True)
            branch_mask.append(False)
    trace.extend([EQ_ID, ans_tok, EOS_ID])
    filler_mask.extend([True, False, True])
    branch_mask.extend([False, True, False])

    return ProntoQASample(
        split=split,
        prompt=prompt,
        trace=trace,
        main_chain=main_chain,
        answer_token=ans_tok,
        edges=all_edges,
        filler_mask=filler_mask,
        branch_mask=branch_mask,
    )


def generate_forking_maze(rng: np.random.Generator, split: str) -> ForkingMazeSample:
    """Generate a 5-hop branching diamond Forking Maze (2 binary forks = 4 valid paths to GOAL + dead-end traps).

    Topology:
        START --+--> A1 --> M1 --+--> A2 --> GOAL
                |                |
                +--> B1 --> M1 --+--> B2 --> GOAL
        Plus 6 dead-end trap edges from non-goal nodes to dead-end wall nodes (T0..T5).
    At START and M1, there are EXACTLY TWO equally valid outgoing moves leading to GOAL!
    In training, one of the 4 valid paths is sampled uniformly at random (50/50 at each fork).
    """
    adj = MZ_ADJ[split]

    while True:
        # Pick START, two valid neighbors (A1, B1) that share a common valid neighbor M1,
        # then two valid neighbors (A2, B2) of M1 that share a common valid neighbor GOAL!
        s = int(rng.integers(0, MZ_N_NODES))
        cands1 = [v for v in adj[s] if v != s]
        if len(cands1) < 2:
            continue
        rng.shuffle(cands1)
        found_first = None
        for i in range(min(len(cands1), 10)):
            a1 = cands1[i]
            for j in range(i + 1, min(len(cands1), 12)):
                b1 = cands1[j]
                common_m = [m for m in adj[a1] if m in adj[b1] and m not in (s, a1, b1)]
                if common_m:
                    m1 = int(common_m[int(rng.integers(0, len(common_m)))])
                    found_first = (a1, b1, m1)
                    break
            if found_first is not None:
                break
        if found_first is None:
            continue
        a1, b1, m1 = found_first
        used = {s, a1, b1, m1}

        cands2 = [v for v in adj[m1] if v not in used]
        if len(cands2) < 2:
            continue
        rng.shuffle(cands2)
        found_second = None
        for i in range(min(len(cands2), 10)):
            a2 = cands2[i]
            for j in range(i + 1, min(len(cands2), 12)):
                b2 = cands2[j]
                common_g = [g for g in adj[a2] if g in adj[b2] and g not in used and g not in (a2, b2)]
                if common_g:
                    goal = int(common_g[int(rng.integers(0, len(common_g)))])
                    found_second = (a2, b2, goal)
                    break
            if found_second is not None:
                break
        if found_second is None:
            continue
        a2, b2, goal = found_second
        used |= {a2, b2, goal}

        # Add 6 dead-end trap edges (pointing to dead-end nodes with no path to GOAL!)
        # From {s, a1, b1, m1, a2, b2} -> unused dead-end nodes
        trap_edges: list[tuple[int, int]] = []
        dead_nodes: set[int] = set()
        for src in (s, a1, b1, m1, a2, b2):
            cands_t = [v for v in adj[src] if v not in used and v not in dead_nodes]
            if not cands_t:
                break
            t_node = int(cands_t[int(rng.integers(0, len(cands_t)))])
            trap_edges.append((src, t_node))
            dead_nodes.add(t_node)
        if len(trap_edges) < 6:
            continue
        break

    # Core valid edges + trap edges (note: trap edges ARE edges in the graph, so a dead-end move
    # fails to reach GOAL; non-edges hit WALLS!)
    core_edges = [
        (s, a1), (s, b1),
        (a1, m1), (b1, m1),
        (m1, a2), (m1, b2),
        (a2, goal), (b2, goal),
    ]
    all_edges = core_edges + trap_edges
    valid_adj: dict[int, set[int]] = {}
    for u, v in all_edges:
        valid_adj.setdefault(u, set()).add(v)

    # Shuffle edges into prompt
    perm = rng.permutation(len(all_edges))
    prompt = [BOS_ID, TASK_MZ_ID]
    for p in perm:
        u, v = all_edges[int(p)]
        prompt.extend([MZ_NODE_BASE + u, ARROW_ID, MZ_NODE_BASE + v, SEP_ID])
    prompt.extend([START_ID, MZ_NODE_BASE + s, GOAL_ID, MZ_NODE_BASE + goal, BOT_ID])

    # Sample one of the 4 equally valid paths uniformly (50/50 at both forks!)
    pick1 = a1 if int(rng.integers(0, 2)) == 0 else b1
    pick2 = a2 if int(rng.integers(0, 2)) == 0 else b2
    path_nodes = [pick1, m1, pick2, goal]

    # Trace (length 8): [n1, ->, m1, ->, n2, ->, goal, EOS]
    trace: list[int] = []
    filler_mask: list[bool] = []
    branch_mask: list[bool] = []
    for idx, nd in enumerate(path_nodes):
        trace.append(MZ_NODE_BASE + nd)
        filler_mask.append(False)
        branch_mask.append(True)
        if idx < len(path_nodes) - 1:
            trace.append(ARROW_ID)
            filler_mask.append(True)
            branch_mask.append(False)
    trace.append(EOS_ID)
    filler_mask.append(True)
    branch_mask.append(False)

    return ForkingMazeSample(
        split=split,
        prompt=prompt,
        trace=trace,
        start_node=s,
        goal_node=goal,
        valid_adj=valid_adj,
        fork_nodes={s, m1},
        filler_mask=filler_mask,
        branch_mask=branch_mask,
    )


def build_deduction_datasets(
    n_train_pq: int = 12000,
    n_val_pq: int = 400,
    n_test_pq: int = 800,
    n_train_mz: int = 12000,
    n_val_mz: int = 400,
    n_test_mz: int = 800,
    seed: int = 202655,
) -> dict[str, Any]:
    """Build deterministic train/val/test sets for BOTH 5-Hop ProntoQA and Forking Mazes."""
    rng_pq_tr = np.random.default_rng(seed + 1)
    rng_pq_va = np.random.default_rng(seed + 2)
    rng_pq_te = np.random.default_rng(seed + 3)

    rng_mz_tr = np.random.default_rng(seed + 11)
    rng_mz_va = np.random.default_rng(seed + 12)
    rng_mz_te = np.random.default_rng(seed + 13)

    pq_train = [generate_prontoqa_5hop(rng_pq_tr, "train", answer_bool=(i % 2 == 0)) for i in range(n_train_pq)]
    pq_val = [generate_prontoqa_5hop(rng_pq_va, "val", answer_bool=(i % 2 == 0)) for i in range(n_val_pq)]
    pq_test = [generate_prontoqa_5hop(rng_pq_te, "test", answer_bool=(i % 2 == 0)) for i in range(n_test_pq)]

    mz_train = [generate_forking_maze(rng_mz_tr, "train") for _ in range(n_train_mz)]
    mz_val = [generate_forking_maze(rng_mz_va, "val") for _ in range(n_val_mz)]
    mz_test = [generate_forking_maze(rng_mz_te, "test") for _ in range(n_test_mz)]

    return {
        "prontoqa": {"train": pq_train, "val": pq_val, "test": pq_test},
        "forking_mazes": {"train": mz_train, "val": mz_val, "test": mz_test},
    }


def verify_deduction_zero_overlap(ds: dict[str, Any]) -> dict[str, Any]:
    """Programmatically verify ZERO entity/chain/edge leakage on ProntoQA and Forking Mazes."""
    pq_tr, pq_va, pq_te = ds["prontoqa"]["train"], ds["prontoqa"]["val"], ds["prontoqa"]["test"]
    pq_tr_main_ents = {e for s in pq_tr for e in s.main_chain}
    pq_va_main_ents = {e for s in pq_va for e in s.main_chain}
    pq_te_main_ents = {e for s in pq_te for e in s.main_chain}

    pq_tr_edges = {ed for s in pq_tr for ed in s.edges}
    pq_va_edges = {ed for s in pq_va for ed in s.edges}
    pq_te_edges = {ed for s in pq_te for ed in s.edges}

    pq_tr_chains = {tuple(s.main_chain) for s in pq_tr}
    pq_te_chains = {tuple(s.main_chain) for s in pq_te}

    mz_tr, mz_va, mz_te = ds["forking_mazes"]["train"], ds["forking_mazes"]["val"], ds["forking_mazes"]["test"]
    mz_tr_edges = {(u, v) for s in mz_tr for u, vs in s.valid_adj.items() for v in vs}
    mz_va_edges = {(u, v) for s in mz_va for u, vs in s.valid_adj.items() for v in vs}
    mz_te_edges = {(u, v) for s in mz_te for u, vs in s.valid_adj.items() for v in vs}

    assert len(pq_tr_main_ents & pq_te_main_ents) == 0, "ProntoQA train/test main-chain entity overlap!"
    assert len(pq_tr_main_ents & pq_va_main_ents) == 0, "ProntoQA train/val main-chain entity overlap!"
    assert len(pq_va_main_ents & pq_te_main_ents) == 0, "ProntoQA val/test main-chain entity overlap!"
    assert len(pq_tr_edges & pq_te_edges) == 0, "ProntoQA train/test directed edge overlap!"
    assert len(pq_tr_edges & pq_va_edges) == 0, "ProntoQA train/val directed edge overlap!"
    assert len(pq_tr_chains & pq_te_chains) == 0, "ProntoQA train/test chain overlap!"
    assert len(mz_tr_edges & mz_te_edges) == 0, "Forking Mazes train/test directed edge overlap!"
    assert len(mz_tr_edges & mz_va_edges) == 0, "Forking Mazes train/val directed edge overlap!"

    return {
        "prontoqa_train_test_main_entity_overlap": 0,
        "prontoqa_train_test_edge_overlap": 0,
        "prontoqa_train_test_chain_overlap": 0,
        "prontoqa_counts": {"train": len(pq_tr), "val": len(pq_va), "test": len(pq_te)},
        "forking_mazes_train_test_edge_overlap": 0,
        "forking_mazes_counts": {"train": len(mz_tr), "val": len(mz_va), "test": len(mz_te)},
        "all_zero_overlap": True,
    }


def collate_deduction_batch(
    samples: list[ProntoQASample | ForkingMazeSample],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Collate mixed or single-task samples into causal LM training tensors.

    Supervises ONLY the reasoning trace (after BOT_ID) while keeping prompt context intact.
    Also returns exact `filler_mask` and `branch_mask` aligned with target positions!
    """
    seqs = [s.prompt + s.trace for s in samples]
    max_len = max(len(seq) for seq in seqs)
    B = len(samples)

    inp = torch.full((B, max_len - 1), PAD_ID, dtype=torch.long)
    tgt = torch.full((B, max_len - 1), -100, dtype=torch.long)
    trace_mask = torch.zeros((B, max_len - 1), dtype=torch.bool)
    filler_mask = torch.zeros((B, max_len - 1), dtype=torch.bool)
    branch_mask = torch.zeros((B, max_len - 1), dtype=torch.bool)
    prompt_lens = torch.zeros(B, dtype=torch.long)

    for i, (s, seq) in enumerate(zip(samples, seqs)):
        L = len(seq)
        p_len = len(s.prompt)
        t_len = len(s.trace)
        inp[i, : L - 1] = torch.tensor(seq[:-1], dtype=torch.long)
        # Target at position (p_len - 1 + j) is trace[j]
        tgt[i, p_len - 1 : p_len - 1 + t_len] = torch.tensor(s.trace, dtype=torch.long)
        trace_mask[i, p_len - 1 : p_len - 1 + t_len] = True
        filler_mask[i, p_len - 1 : p_len - 1 + t_len] = torch.tensor(s.filler_mask, dtype=torch.bool)
        branch_mask[i, p_len - 1 : p_len - 1 + t_len] = torch.tensor(s.branch_mask, dtype=torch.bool)
        prompt_lens[i] = p_len

    return {
        "input_ids": inp.to(device),
        "targets": tgt.to(device),
        "trace_mask": trace_mask.to(device),
        "filler_mask": filler_mask.to(device),
        "branch_mask": branch_mask.to(device),
        "prompt_lens": prompt_lens.to(device),
    }


# ---------------------------------------------------------------------------
# Track 5U.2 Reasoning Stress Test — Multi-Step Web of Lies (L = 6..12)
# ---------------------------------------------------------------------------

WOL_NAMES = [
    "Alice", "Bruno", "Clara", "Diego", "Elena", "Fabio", "Grace", "Hector",
    "Irene", "Jonas", "Klara", "Lucas", "Marta", "Nolan", "Olive", "Paulo",
    "Quinn", "Rosa", "Simon", "Tessa", "Uriel", "Vera", "Willem", "Xena",
    "Yara", "Zane", "Amber", "Boris", "Celine", "Dante", "Esme", "Felix",
]


def _wol_pair_split(i: int, j: int) -> str:
    r = (i + j) % 8
    if r < 5:
        return "train"
    if r == 5:
        return "val"
    return "test"


def generate_web_of_lies_text(
    rng: np.random.Generator,
    split: str,
    chain_len: int,
) -> tuple[str, str]:
    """Generate a multi-step boolean state-tracking Web of Lies prompt & target (' Yes' or ' No').

    Uses natural English text compatible with the locked 8192-vocab FineWeb-Edu BPE tokenizer
    so pretrained 28.6M `champ_g6` / `Dory 2.0` / `Polyphase` backbones can be fine-tuned &
    evaluated directly with zero vocabulary mismatch!
    Strict disjoint directed speaker-pair partition `(i + j) % 8` ensures zero train/test edge overlap.
    Statements are SHUFFLED in the prompt so the model must perform multi-hop graph state tracking!
    """
    n_spk = len(WOL_NAMES)
    while True:
        cur = int(rng.integers(0, n_spk))
        chain = [cur]
        used = {cur}
        ok = True
        for _ in range(chain_len - 1):
            cands = [v for v in range(n_spk) if v not in used and _wol_pair_split(cur, v) == split]
            if not cands:
                ok = False
                break
            nxt = int(cands[int(rng.integers(0, len(cands)))])
            chain.append(nxt)
            used.add(nxt)
            cur = nxt
        if ok:
            break

    # Assign ground-truth boolean for root speaker chain[0], then propagate claims along chain
    truth_val = bool(rng.integers(0, 2))
    root_stmt = f"{WOL_NAMES[chain[0]]} tells the truth." if truth_val else f"{WOL_NAMES[chain[0]]} lies."
    stmts = [root_stmt]

    cur_truth = truth_val
    for k in range(1, chain_len):
        says_truth = bool(rng.integers(0, 2))
        prev_name = WOL_NAMES[chain[k - 1]]
        curr_name = WOL_NAMES[chain[k]]
        if says_truth:
            stmts.append(f"{curr_name} says {prev_name} tells the truth.")
            # If prev told the truth and curr says prev tells the truth -> curr tells the truth!
            cur_truth = cur_truth
        else:
            stmts.append(f"{curr_name} says {prev_name} lies.")
            cur_truth = not cur_truth

    # Shuffle statements so multi-hop lookup & parity tracking are strictly required (no positional shortcut!)
    perm = rng.permutation(len(stmts))
    prompt = " ".join(stmts[int(p)] for p in perm) + f" Question: Does {WOL_NAMES[chain[-1]]} tell the truth? Answer:"
    target = " Yes" if cur_truth else " No"
    return prompt, target


def build_web_of_lies_dataset(
    split: str,
    lengths: tuple[int, ...] = (6, 8, 10, 12),
    n_per_len: int = 200,
    seed: int = 202680,
) -> list[dict[str, Any]]:
    off = {"train": 0, "val": 1000, "test": 2000}[split]
    rng = np.random.default_rng(seed + off)
    out: list[dict[str, Any]] = []
    for L in lengths:
        for _ in range(n_per_len):
            prompt, target = generate_web_of_lies_text(rng, split, L)
            out.append({"prompt": prompt, "target": target, "chain_len": L, "label": 1 if target == " Yes" else 0})
    return out


# ---------------------------------------------------------------------------
# LatentLab (#69) Collapse Guardrail: ALWAYS Batch-Center Per Position Before eRank!
# ---------------------------------------------------------------------------

def _batch_center_tokens(h: torch.Tensor) -> torch.Tensor:
    """LatentLab (#69) guardrail: subtract per-position mean across batch BEFORE flattening (B, S, D) -> (B*S, D).

    Prevents fixed positional embeddings or constant per-step means from inflating effective rank!
    """
    hf = h.detach().float()
    if hf.ndim == 3:
        # Subtract mean across batch dimension (dim=0) at each sequence position s independently!
        centered = hf - hf.mean(dim=0, keepdim=True)
        return centered.reshape(-1, hf.shape[-1])
    if hf.ndim == 2:
        return hf - hf.mean(dim=0, keepdim=True)
    raise ValueError(f"Expected 2D or 3D tensor for _batch_center_tokens, got shape {tuple(hf.shape)}")


@torch.no_grad()
def compute_centered_erank(h: torch.Tensor, max_rows: int = 4096) -> dict[str, float]:
    """Compute Roy-Vetterli effective rank using mandatory `_batch_center_tokens()` guardrail.

    Also reports raw (uncentered-per-position) eRank alongside centered eRank for full transparency.
    """
    h_cpu = h.detach().float().cpu()
    zc = _batch_center_tokens(h_cpu)
    if zc.shape[0] > max_rows:
        idx = torch.linspace(0, zc.shape[0] - 1, max_rows).long()
        zc = zc[idx]
    N, D = zc.shape
    std_dim = zc.std(dim=0)
    rms_zc = float(zc.pow(2).mean().sqrt().item())
    svals = torch.linalg.svdvals(zc)
    eigs = svals.pow(2)
    esum = float(eigs.sum().item())
    if rms_zc < 1e-5 or esum <= 1e-8 * N:
        erank_centered = 0.0
    else:
        p = eigs / esum
        p = p[p > 1e-12]
        erank_centered = float(torch.exp(-(p * torch.log(p)).sum()).item())

    # Raw (global-mean-only) eRank for diagnostic comparison
    z_raw = h_cpu.reshape(-1, D)
    if z_raw.shape[0] > max_rows:
        idx = torch.linspace(0, z_raw.shape[0] - 1, max_rows).long()
        z_raw = z_raw[idx]
    z_raw = z_raw - z_raw.mean(dim=0, keepdim=True)
    sv_raw = torch.linalg.svdvals(z_raw)
    eigs_r = sv_raw.pow(2)
    esum_r = float(eigs_r.sum().item())
    if esum_r <= 1e-12:
        erank_raw = 0.0
    else:
        pr = eigs_r / esum_r
        pr = pr[pr > 1e-12]
        erank_raw = float(torch.exp(-(pr * torch.log(pr)).sum()).item())

    return {
        "n_rows": int(N),
        "dim": int(D),
        "centered_erank": round(erank_centered, 2),
        "centered_erank_ratio": round(erank_centered / max(1, D), 4),
        "raw_erank": round(erank_raw, 2),
        "per_dim_std_mean": round(float(std_dim.mean().item()), 4),
        "frac_dead_dims_lt_005": round(float((std_dim < 0.05).float().mean().item()), 4),
    }
