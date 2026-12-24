"""Phase 3 — Gate 3E Synthetic OOD Multi-Step Reasoning Benchmarks (Tasks A & B).

Zero-leakage, deterministic, shortcut-resistant, RoPE-length-matched multi-step reasoning benchmarks:
  - Task A (`prontoqa`): ProntoQA-style multi-hop syllogistic proof graphs
      * Train: 3-5 hops | Val ID: 3-5 hops | Test OOD: 7-9 hops
      * Anti-shortcut mirror distractor chain of equal length ending in OPPOSITE truth value
        (both TRUE and FALSE appear exactly once in every prompt!) + isolated distractor rules
        so EVERY prompt has the exact same total rule count (20 rules -> fixed prompt length
        across ID and OOD, eliminating RoPE length-shift confounds!).
      * 64 entity tokens `E0..E63` with STRICT Latin-square disjoint directed-edge partition
        `(u + v) % 8`: {0..4} train (2,560 edges) / {5} val_id (512 edges) / {6, 7} test_ood (1,024 edges).
        -> 0% directed rule edge overlap across splits, 100% atomic token coverage!
      * Frozen linear probe: 64-way exact active-node readout at every hop k=1..9 (chance = 1.56%).
      * Trivial majority / copy-last-bool baseline = ~50.0%.
  - Task B (`modarith`): Multi-step signed modular arithmetic register chains (M = 97 prime)
      * Train: 3-6 steps | Val ID: 3-6 steps | Test OOD: 8-10 steps
      * Non-commutative ops `{+, -, r-}` (`r-` is `(a - s) mod 97`) with `a in [1..15]`
        over 12 register variables `V0..V11` (target `V_t` + 2 distractors `V_d1, V_d2`),
        padded to exact 12 updates per prompt (fixed 66-token prompt length across ID & OOD!).
      * Target-primary-distractor pair `(V_t, V_d1)` partitioned via `(t + d1) % 6`:
        {0,1,2,3} train / {4} val_id / {5} test_ood (0% `(V_t, V_d1)` overlap; `V_d2` ranges
        over remaining variables, so `(V_t, V_d2)` overlaps across splits).
      * Uniform 4-token step format: `[op_k, N_{a_k}, =, N_{s_k}]`.
      * Frozen linear probe: 97-way exact intermediate register value `s_k` at hops k=1..10 (chance = 1.03%).
      * Trivial majority / copy-init baseline = ~1.03% (1/97).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Compact Unified Reasoning Vocabulary (256 tokens, exact multiple of 128)
# ---------------------------------------------------------------------------

VOCAB_SIZE = 256
MODULUS = 97
STEP_LEN = 4  # Every reasoning step in BOTH Task A and Task B has exact length 4 tokens!

PAD_ID = 0
BOS_ID = 1
SEP_ID = 2
ARROW_ID = 3
NARROW_ID = 4
QUERY_ID = 5
QMARK_ID = 6
BOT_ID = 7
EOT_ID = 8
EOS_ID = 9
TRUE_ID = 10
FALSE_ID = 11
EQ_ID = 12
ADD_ID = 13
SUB_ID = 14
RSUB_ID = 15

# Entity / Register tokens: E0..E63 (16..79); Task B variable tokens: V0..V11 (80..91)
ENT_BASE = 16
N_ENT = 64
VAR_BASE = 80
N_VAR = 12

# Number tokens: N0..N96 (96..192)
NUM_BASE = 96

# Fixed total rule count per prompt across BOTH ID and OOD (eliminates RoPE length confound!)
PRONTOQA_TOTAL_RULES = 20  # 2*S (max 18) + isolated distractors = 20 edges + 2 terminal facts
MODARITH_TOTAL_UPDATES = 12  # S target updates (3..10) + (12-S) distractor updates = exact 12 updates!


def id_to_str(tid: int) -> str:
    special = {
        PAD_ID: "<PAD>",
        BOS_ID: "<BOS>",
        SEP_ID: ";",
        ARROW_ID: "->",
        NARROW_ID: "!>",
        QUERY_ID: "Q:",
        QMARK_ID: "?",
        BOT_ID: "<BOT>",
        EOT_ID: "<EOT>",
        EOS_ID: "<EOS>",
        TRUE_ID: "TRUE",
        FALSE_ID: "FALSE",
        EQ_ID: "=",
        ADD_ID: "+",
        SUB_ID: "-",
        RSUB_ID: "r-",
    }
    if tid in special:
        return special[tid]
    if ENT_BASE <= tid < ENT_BASE + N_ENT:
        return f"E{tid - ENT_BASE}"
    if VAR_BASE <= tid < VAR_BASE + N_VAR:
        return f"V{tid - VAR_BASE}"
    if NUM_BASE <= tid < NUM_BASE + MODULUS:
        return f"N{tid - NUM_BASE}"
    return f"<U{tid}>"


# ---------------------------------------------------------------------------
# Strict Latin-Square Disjoint Edge Partition (0% Edge Overlap Across Splits!)
# ---------------------------------------------------------------------------

def _allowed_edge_residues(split: str) -> set[int]:
    if split == "train":
        return {0, 1, 2, 3, 4}
    if split == "val_id":
        return {5}
    if split == "test_ood":
        return {6, 7}
    raise ValueError(f"Unknown split: {split}")


def _build_split_adj() -> dict[str, dict[int, list[int]]]:
    adj: dict[str, dict[int, list[int]]] = {}
    for sp in ("train", "val_id", "test_ood"):
        res = _allowed_edge_residues(sp)
        adj[sp] = {
            u: [v for v in range(N_ENT) if v != u and ((u + v) % 8) in res]
            for u in range(N_ENT)
        }
    return adj


def _build_modarith_triples() -> dict[str, list[tuple[int, int, int]]]:
    """Partition ordered (target, d1, d2) triples by `(target + d1) % 6` -> 0% (target, d1) overlap!"""
    out: dict[str, list[tuple[int, int, int]]] = {"train": [], "val_id": [], "test_ood": []}
    for t in range(N_VAR):
        for d1 in range(N_VAR):
            if d1 == t:
                continue
            r = (t + d1) % 6
            sp = "train" if r < 4 else ("val_id" if r == 4 else "test_ood")
            for d2 in range(N_VAR):
                if d2 == t or d2 == d1:
                    continue
                out[sp].append((t, d1, d2))
    return out


SPLIT_ADJ = _build_split_adj()
MODARITH_TRIPLES = _build_modarith_triples()


@dataclass
class ReasoningSample:
    task: str
    split: str
    n_steps: int
    prompt: list[int]
    step_tokens: list[int]     # exact length = n_steps * STEP_LEN (4 * S)
    answer_token: int          # discrete answer token (TRUE/FALSE or N0..N96)
    probe_targets: list[int]   # length n_steps: Task A -> dst_k (0..63); Task B -> s_k (0..96)
    probe_targets_aux: list[int]
    init_value_token: int      # for trivial copy heuristic audit


def _sample_disjoint_chain(
    rng: np.random.Generator,
    adj: dict[int, list[int]],
    length: int,
    used: set[int],
) -> list[int] | None:
    avail_start = [u for u in range(N_ENT) if u not in used]
    if not avail_start:
        return None
    cur = int(avail_start[int(rng.integers(0, len(avail_start)))])
    chain = [cur]
    local_used = set(used) | {cur}
    for _ in range(length):
        cands = [v for v in adj[cur] if v not in local_used]
        if not cands:
            return None
        nxt = int(cands[int(rng.integers(0, len(cands)))])
        chain.append(nxt)
        local_used.add(nxt)
        cur = nxt
    return chain


def _sample_isolated_distractor_edges(
    rng: np.random.Generator,
    adj: dict[int, list[int]],
    n_extra: int,
    used_srcs: set[int],
    used_all: set[int],
) -> list[tuple[int, int]] | None:
    """Sample `n_extra` distractor edges whose sources NEVER collide with main/mirror chain nodes."""
    edges: list[tuple[int, int]] = []
    cur_srcs = set(used_srcs)
    avail = [u for u in range(N_ENT) if u not in used_all]
    rng.shuffle(avail)
    for u in avail:
        if len(edges) >= n_extra:
            break
        if u in cur_srcs:
            continue
        cands = [v for v in adj[u] if v not in used_all and v != u]
        if not cands:
            continue
        v = int(cands[int(rng.integers(0, len(cands)))])
        edges.append((u, v))
        cur_srcs.add(u)
    if len(edges) < n_extra:
        return None
    return edges


def generate_prontoqa_sample(
    rng: np.random.Generator,
    split: str,
    n_steps: int,
    answer_bool: bool | None = None,
) -> ReasoningSample:
    adj = SPLIT_ADJ[split]
    n_extra = PRONTOQA_TOTAL_RULES - 2 * n_steps
    assert n_extra >= 0

    while True:
        main_chain = _sample_disjoint_chain(rng, adj, n_steps, set())
        if main_chain is None:
            continue
        used = set(main_chain)
        dist_chain = _sample_disjoint_chain(rng, adj, n_steps, used)
        if dist_chain is None:
            continue
        used |= set(dist_chain)
        extra_edges = _sample_isolated_distractor_edges(rng, adj, n_extra, used, used)
        if extra_edges is None:
            continue
        break

    ans = bool(rng.integers(0, 2)) if answer_bool is None else bool(answer_bool)
    ans_tok = TRUE_ID if ans else FALSE_ID
    opp_tok = FALSE_ID if ans else TRUE_ID

    facts: list[tuple[int, int]] = []
    for k in range(n_steps):
        facts.append((ENT_BASE + main_chain[k], ENT_BASE + main_chain[k + 1]))
        facts.append((ENT_BASE + dist_chain[k], ENT_BASE + dist_chain[k + 1]))
    for u, v in extra_edges:
        facts.append((ENT_BASE + u, ENT_BASE + v))
    facts.append((ENT_BASE + main_chain[-1], ans_tok))
    facts.append((ENT_BASE + dist_chain[-1], opp_tok))

    perm = rng.permutation(len(facts))
    prompt = [BOS_ID]
    last_bool_tok = ans_tok
    for p in perm:
        a, b = facts[int(p)]
        prompt.extend([a, b, SEP_ID])
        if b in (TRUE_ID, FALSE_ID):
            last_bool_tok = b
    prompt.extend([QUERY_ID, BOT_ID, ENT_BASE + main_chain[0]])

    step_tokens: list[int] = []
    probe_dst: list[int] = []
    probe_aux: list[int] = []
    for k in range(n_steps):
        dst = main_chain[k + 1]
        step_tokens.extend([ENT_BASE + dst, ARROW_ID, SEP_ID, ENT_BASE + dst])
        probe_dst.append(dst)
        probe_aux.append(1 if ans else 0)

    return ReasoningSample(
        task="prontoqa",
        split=split,
        n_steps=n_steps,
        prompt=prompt,
        step_tokens=step_tokens,
        answer_token=ans_tok,
        probe_targets=probe_dst,
        probe_targets_aux=probe_aux,
        init_value_token=last_bool_tok,
    )


def generate_modarith_sample(
    rng: np.random.Generator,
    split: str,
    n_steps: int,
) -> ReasoningSample:
    """Multi-step signed modular arithmetic register chain (M = 97 prime, non-commutative, fixed 12 updates).

    Prompt has 1 target register `V_t` + 2 distractor registers `V_d1, V_d2` (strictly disjoint
    `(V_t, V_d1)` pairs across train/val_id/test_ood) and ALWAYS exact 12 sequential updates
    (`n_steps` target updates interleaved with `12 - n_steps` distractor updates -> fixed 57-tok prompt!).
    """
    triples = MODARITH_TRIPLES[split]
    vt, vd1, vd2 = triples[int(rng.integers(0, len(triples)))]

    s0 = int(rng.integers(0, MODULUS))
    u0 = int(rng.integers(0, MODULUS))
    w0 = int(rng.integers(0, MODULUS))

    ops_choice = [ADD_ID, SUB_ID, RSUB_ID]
    target_updates: list[tuple[int, int, int]] = []
    states: list[int] = []
    ops_idx: list[int] = []
    cur = s0
    for _ in range(n_steps):
        op_i = int(rng.integers(0, 3))
        op = ops_choice[op_i]
        a = int(rng.integers(1, 16))  # 1..15 (M=97 prime, 4,365 non-commutative transitions)
        if op == ADD_ID:
            cur = (cur + a) % MODULUS
        elif op == SUB_ID:
            cur = (cur - a) % MODULUS
        else:
            cur = (a - cur) % MODULUS
        target_updates.append((vt, op, a))
        states.append(cur)
        ops_idx.append(op_i)

    # 1 leading distractor update + S contiguous target updates + (11-S) trailing distractor updates
    # -> exact fixed 12 updates (66-tok prompt) across ID (3-6) and OOD (8-10)!
    # Eliminates blind counting ambiguity while strictly requiring sequential non-commutative mod-97
    # execution and dynamic halting when the register switches from V_t to trailing distractors V_d1/V_d2!
    n_dist = MODARITH_TOTAL_UPDATES - n_steps
    assert n_dist >= 2
    n_pre = 1
    n_post = n_dist - n_pre
    pre_updates = [
        (vd1 if int(rng.integers(0, 2)) == 0 else vd2, ops_choice[int(rng.integers(0, 3))], int(rng.integers(1, 16)))
        for _ in range(n_pre)
    ]
    post_updates = [
        (vd1 if int(rng.integers(0, 2)) == 0 else vd2, ops_choice[int(rng.integers(0, 3))], int(rng.integers(1, 16)))
        for _ in range(n_post)
    ]
    updates = pre_updates + target_updates + post_updates

    # Fixed-length 63-token prompt across ALL S in {3..10}
    inits = [(vt, s0), (vd1, u0), (vd2, w0)]
    init_perm = rng.permutation(3)
    prompt = [BOS_ID, QUERY_ID, VAR_BASE + vt, SEP_ID]
    for p in init_perm:
        v, val = inits[int(p)]
        prompt.extend([VAR_BASE + v, EQ_ID, NUM_BASE + val, SEP_ID])
    for v, op, a in updates:
        prompt.extend([VAR_BASE + v, op, NUM_BASE + a, SEP_ID])
    # End prompt with `[BOT, N_{s0}]` so step 1 starts cleanly from s0 (copy_s0 baseline = 1.03%!)
    prompt.extend([BOT_ID, NUM_BASE + s0])

    # Exact 4-token step format: `[op_k, N_{a_k}, =, N_{s_k}]`
    step_tokens: list[int] = []
    for k in range(n_steps):
        _, op, a = target_updates[k]
        step_tokens.extend([op, NUM_BASE + a, EQ_ID, NUM_BASE + states[k]])

    ans_tok = NUM_BASE + states[-1]
    return ReasoningSample(
        task="modarith",
        split=split,
        n_steps=n_steps,
        prompt=prompt,
        step_tokens=step_tokens,
        answer_token=ans_tok,
        probe_targets=states,
        probe_targets_aux=ops_idx,
        init_value_token=NUM_BASE + s0,
    )


def get_step_range(task: str, split: str) -> list[int]:
    if task == "prontoqa":
        return [3, 4, 5] if split in ("train", "val_id") else [7, 8, 9]
    if task == "modarith":
        return [3, 4, 5, 6] if split in ("train", "val_id") else [8, 9, 10]
    raise ValueError(f"Unknown task: {task}")


def build_eval_dataset(task: str, split: str, n_per_step: int = 300, seed: int = 20260) -> list[ReasoningSample]:
    split_offset = {"train": 0, "val_id": 1000, "test_ood": 2000}[split]
    task_offset = {"prontoqa": 0, "modarith": 10000}[task]
    rng = np.random.default_rng(seed + split_offset + task_offset)
    steps_list = get_step_range(task, split)
    samples: list[ReasoningSample] = []
    for s in steps_list:
        for i in range(n_per_step):
            if task == "prontoqa":
                samples.append(generate_prontoqa_sample(rng, split, s, answer_bool=(i % 2 == 0)))
            else:
                samples.append(generate_modarith_sample(rng, split, s))
    return samples


def sample_train_batch(
    task: str,
    batch_size: int,
    rng: np.random.Generator,
    homogeneous_steps: bool = True,
) -> list[ReasoningSample]:
    steps_list = get_step_range(task, "train")
    shared_s = int(steps_list[int(rng.integers(0, len(steps_list)))]) if homogeneous_steps else None
    out: list[ReasoningSample] = []
    for _ in range(batch_size):
        s = shared_s if shared_s is not None else int(steps_list[int(rng.integers(0, len(steps_list)))])
        if task == "prontoqa":
            out.append(generate_prontoqa_sample(rng, "train", s))
        else:
            out.append(generate_modarith_sample(rng, "train", s))
    return out


# ---------------------------------------------------------------------------
# Batch Collation Helpers for Direct, Explicit CoT, and StepJEPA
# ---------------------------------------------------------------------------

def collate_direct(samples: list[ReasoningSample], device: torch.device) -> dict[str, torch.Tensor]:
    seqs = [s.prompt + [EOT_ID, s.answer_token, EOS_ID] for s in samples]
    max_len = max(len(seq) for seq in seqs)
    B = len(samples)
    inp = torch.full((B, max_len - 1), PAD_ID, dtype=torch.long)
    tgt = torch.full((B, max_len - 1), -100, dtype=torch.long)
    ans_pos = torch.zeros(B, dtype=torch.long)
    ans_tok = torch.zeros(B, dtype=torch.long)

    for i, (s, seq) in enumerate(zip(samples, seqs)):
        L = len(seq)
        inp[i, : L - 1] = torch.tensor(seq[:-1], dtype=torch.long)
        p_len = len(s.prompt)
        tgt[i, p_len - 1 : L - 1] = torch.tensor(seq[p_len:], dtype=torch.long)
        ans_pos[i] = p_len
        ans_tok[i] = s.answer_token

    return {
        "input_ids": inp.to(device),
        "targets": tgt.to(device),
        "ans_pos": ans_pos.to(device),
        "ans_tok": ans_tok.to(device),
    }


def collate_cot(samples: list[ReasoningSample], device: torch.device) -> dict[str, torch.Tensor]:
    seqs = [
        (s.prompt + s.step_tokens + [s.answer_token, EOT_ID, s.answer_token, EOS_ID])
        if s.task == "prontoqa"
        else (s.prompt + s.step_tokens + [EOT_ID, s.answer_token, EOS_ID])
        for s in samples
    ]
    max_len = max(len(seq) for seq in seqs)
    B = len(samples)
    inp = torch.full((B, max_len - 1), PAD_ID, dtype=torch.long)
    tgt = torch.full((B, max_len - 1), -100, dtype=torch.long)
    prompt_lens = torch.zeros(B, dtype=torch.long)
    n_steps = torch.zeros(B, dtype=torch.long)
    ans_tok = torch.zeros(B, dtype=torch.long)

    for i, (s, seq) in enumerate(zip(samples, seqs)):
        L = len(seq)
        p_len = len(s.prompt)
        inp[i, : L - 1] = torch.tensor(seq[:-1], dtype=torch.long)
        tgt[i, p_len - 1 : L - 1] = torch.tensor(seq[p_len:], dtype=torch.long)
        prompt_lens[i] = p_len
        n_steps[i] = s.n_steps
        ans_tok[i] = s.answer_token

    return {
        "input_ids": inp.to(device),
        "targets": tgt.to(device),
        "prompt_lens": prompt_lens.to(device),
        "n_steps": n_steps.to(device),
        "ans_tok": ans_tok.to(device),
    }


def collate_stepjepa(samples: list[ReasoningSample], device: torch.device) -> dict[str, Any]:
    B = len(samples)
    p_lens = [len(s.prompt) for s in samples]
    P_max = max(p_lens)
    S_max = max(s.n_steps for s in samples)

    prompt_ids = torch.full((B, P_max), PAD_ID, dtype=torch.long)
    prompt_mask = torch.zeros((B, P_max), dtype=torch.bool)
    prompt_pos = torch.zeros((B, P_max), dtype=torch.long)
    n_steps = torch.zeros(B, dtype=torch.long)
    ans_tok = torch.zeros(B, dtype=torch.long)

    t_seqs = [
        (s.prompt + s.step_tokens + [s.answer_token, EOT_ID, s.answer_token, EOS_ID])
        if s.task == "prontoqa"
        else (s.prompt + s.step_tokens + [EOT_ID, s.answer_token, EOS_ID])
        for s in samples
    ]
    T_max = max(len(seq) for seq in t_seqs)
    teacher_ids = torch.full((B, T_max - 1), PAD_ID, dtype=torch.long)
    teacher_tgts = torch.full((B, T_max - 1), -100, dtype=torch.long)
    step_token_pos = torch.zeros((B, S_max, STEP_LEN), dtype=torch.long)
    step_valid_mask = torch.zeros((B, S_max), dtype=torch.bool)

    for i, s in enumerate(samples):
        pl = len(s.prompt)
        pad_left = P_max - pl
        prompt_ids[i, pad_left:] = torch.tensor(s.prompt, dtype=torch.long)
        prompt_mask[i, pad_left:] = True
        prompt_pos[i, pad_left:] = torch.arange(pl, dtype=torch.long)
        n_steps[i] = s.n_steps
        ans_tok[i] = s.answer_token

        seq = t_seqs[i]
        L = len(seq)
        teacher_ids[i, : L - 1] = torch.tensor(seq[:-1], dtype=torch.long)
        teacher_tgts[i, pl - 1 : L - 1] = torch.tensor(seq[pl:], dtype=torch.long)
        for st in range(s.n_steps):
            base = pl + st * STEP_LEN
            step_token_pos[i, st] = torch.arange(base, base + STEP_LEN, dtype=torch.long)
            step_valid_mask[i, st] = True

    return {
        "prompt_ids": prompt_ids.to(device),
        "prompt_mask": prompt_mask.to(device),
        "prompt_pos": prompt_pos.to(device),
        "n_steps": n_steps.to(device),
        "ans_tok": ans_tok.to(device),
        "teacher_ids": teacher_ids.to(device),
        "teacher_tgts": teacher_tgts.to(device),
        "step_token_pos": step_token_pos.to(device),
        "step_valid_mask": step_valid_mask.to(device),
        "S_max": S_max,
        "all_same_steps": len({s.n_steps for s in samples}) == 1,
    }


# ---------------------------------------------------------------------------
# Zero-Leakage & Trivial Baseline Auditor
# ---------------------------------------------------------------------------

def audit_benchmarks() -> dict[str, Any]:
    out: dict[str, Any] = {}
    e_tr = {(u, v) for u, vs in SPLIT_ADJ["train"].items() for v in vs}
    e_vi = {(u, v) for u, vs in SPLIT_ADJ["val_id"].items() for v in vs}
    e_oo = {(u, v) for u, vs in SPLIT_ADJ["test_ood"].items() for v in vs}
    assert len(e_tr & e_vi) == 0 and len(e_tr & e_oo) == 0 and len(e_vi & e_oo) == 0
    assert {u for u, _ in e_tr} == {u for u, _ in e_vi} == {u for u, _ in e_oo} == set(range(N_ENT))
    out["disjoint_directed_edges"] = {
        "train": len(e_tr), "val_id": len(e_vi), "test_ood": len(e_oo),
        "edge_overlap": 0, "atomic_entity_coverage_100pct": True,
    }
    p_tr = {(t, d1) for t, d1, _ in MODARITH_TRIPLES["train"]}
    p_vi = {(t, d1) for t, d1, _ in MODARITH_TRIPLES["val_id"]}
    p_oo = {(t, d1) for t, d1, _ in MODARITH_TRIPLES["test_ood"]}
    assert len(p_tr & p_vi) == 0 and len(p_tr & p_oo) == 0 and len(p_vi & p_oo) == 0
    assert {t for t, _ in p_tr} == {t for t, _ in p_vi} == {t for t, _ in p_oo} == set(range(N_VAR))
    out["modarith_disjoint_var_pairs"] = {
        "train": len(p_tr), "val_id": len(p_vi), "test_ood": len(p_oo),
        "pair_overlap": 0, "atomic_var_coverage_100pct": True,
    }

    for task in ("prontoqa", "modarith"):
        tr_steps = set(get_step_range(task, "train"))
        oo_steps = set(get_step_range(task, "test_ood"))
        assert len(tr_steps & oo_steps) == 0
        for split in ("val_id", "test_ood"):
            ds = build_eval_dataset(task, split, n_per_step=300)
            ans_list = [s.answer_token for s in ds]
            _, counts = np.unique(ans_list, return_counts=True)
            maj_acc = float(counts.max() / len(ans_list))
            copy_acc = float(np.mean([s.init_value_token == s.answer_token for s in ds]))
            prompt_lens = [len(s.prompt) for s in ds]
            max_cot = max(len(s.prompt) + len(s.step_tokens) + 4 for s in ds)
            out[f"{task}_{split}"] = {
                "n_samples": len(ds),
                "step_range": sorted(list({s.n_steps for s in ds})),
                "majority_baseline_acc": round(maj_acc, 4),
                "copy_heuristic_acc": round(copy_acc, 4),
                "prompt_len_min_max": [min(prompt_lens), max(prompt_lens)],
                "max_cot_total_len": max_cot,
            }
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(audit_benchmarks(), indent=2))
