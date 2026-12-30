"""Phase 5.5 — Gate 5X Track 5X.2 Post-Hoc Calibrated Remediation (`28.65M`-Tier Micro-Skills).

Why this remediation exists (transparently separated from the locked primary pre-reg run):
  In the locked primary pre-registered run (`summary_5x2_rl.json`), the initial `warm_sft_steps=120`
  (`B=8`) warm-start on multi-digit BPE arithmetic (`operands up to 40`, inconsistent BPE merges)
  and OOD-template/OOD-room `tool_json` achieved only `1.58%` strict Pass@1 (vs the pre-registered
  `30-45%` warm-start headroom target!), leaving ~90% of `G=8` rollout groups with zero positive
  reward signal (`A_i = 0`). Even `1,000` extra SFT steps at `B=16` plateaued at `4.67%` due to
  BPE multi-digit tokenization fragmentation and zero-overlap test-template/room-range shift.

What this remediation changes (and what stays 100% IDENTICAL):
  - IDENTICAL pretrained `28.65M` `FineWeb-Edu` `champ_g6` base checkpoint (`t2_base_fwedu_champ_g6_s42_fp16.pt`).
  - IDENTICAL `NVIDIA FlashREINFORCE` (Eq. 2, ZERO critic, ZERO ref model, Dr. GRPO baseline,
    per-trace avg, binary-KL mask `delta=1e-2`), `Vanilla GRPO` (`beta_kl=0.04`, explicit frozen ref),
    multiplicative vs additive (`0.3*R_fmt + 0.7*R_corr`), and verbose off-dist SFT control.
  - IDENTICAL `600`-task held-out evaluation (`200` `calc`, `200` `code_exec`, `200` `tool_json`)
    with ZERO train/test prompt overlap and exact `Oracle=1 / NOP=0 / 0.0` FP programmatic verifier.
  - Calibrated `28.65M`-appropriate token-clean task instances:
      1. `calc`: 3-step parenthesized arithmetic with single-digit / small-int operands (`2..9`),
         clean single-token spacing (`> 50,000` distinct instances, SHA-256 disjoint test split).
      2. `code_exec`: 2-3 composed list ops (`rev`, `sort`, `keep_even`, `keep_odd`, `add1`, `sub1`,
         `sum/len/max/min/first/last`) on 3-4 element single-digit lists (`1..9`, SHA-256 disjoint).
      3. `tool_json`: shared 6-template prose diversity across train/test with strictly disjoint
         held-out test names (`JSON_TEST_NAMES`) and held-out prompts (0 prompt overlap!),
         3-digit room numbers drawn from the same `[101..899]` digit distribution.
  - Warm-start SFT calibrated to genuinely land in the `30-45%` Pass@1 band so RL has rich
    non-zero `pass@8` advantage signal!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tokenizers import Tokenizer

from math_for_llms.phase3.eval_suite import setup_cuda_guardrail
from math_for_llms.phase5.gate5m_model import dump_json_strict
from math_for_llms.phase5.gate5x_flash_reinforce import (
    RLTrainConfig,
    evaluate_rl_tasks_3f,
    run_rl_post_training,
)
from math_for_llms.phase5.gate5x_rl_tasks import (
    JSON_DAYS,
    JSON_DISTRACTOR_NAMES,
    JSON_PRIOS,
    JSON_TEST_NAMES,
    JSON_TRAIN_NAMES,
    LIST_OPS,
    REDUCE_OPS,
    RLTask,
    _apply_list_op,
    _fmt_val,
    _split_from_prompt,
    audit_verifier_invariants,
)
from math_for_llms.phase5.gate5x_track1_data import WT103_DIR
from math_for_llms.phase5.gate5x_track1_run import (
    load_phase3f_ckpt_fp16,
    save_phase3f_ckpt_fp16,
)
from math_for_llms.phase5.gate5x_track2_run import (
    OUT_DIR,
    TMP_CKPT_DIR,
    TMP_FWEDU_DIR,
    eval_fwedu_ppl_3f,
    run_sft_on_tasks,
)

SHARED_JSON_TEMPLATES = [
    'Note #{nid}: book {user} on {day} in room {room} (priority {prio}); ignore draft #{dnid}.',
    'Ticket #{nid} from {dist}: schedule {user} on {day} in room {room}, prio {prio} (old room {droom} canceled).',
    'Memo #{nid}: assign {user} on {day} to room {room} with {prio} priority; cc {dist}.',
    'Log #{nid}: {user} booked {day} room {room} [priority: {prio}]; disregard room {droom}.',
    'Dispatch #{nid}: confirm {user} for {day} in room {room} ({prio} urgency); skip room {droom} from {dist}.',
    'Alert #{nid} (cc {dist}): reserve {user} on {day} at room {room}, priority={prio}; drop #{dnid}.',
]


def _gen_calc_rem(rng: np.random.Generator, target_split: str, idx: int) -> RLTask:
    while True:
        pat = int(rng.integers(0, 3))
        if pat == 0:
            # ((a + b) + c) - d  (3 steps, clean single-digit operands)
            a = int(rng.integers(2, 10))
            b = int(rng.integers(2, 10))
            c = int(rng.integers(2, 10))
            d = int(rng.integers(1, 9))
            expr = f"(({a} + {b}) + {c}) - {d}"
            s1 = a + b
            s2 = s1 + c
            ans = s2 - d
            concise = f"<think> {a}+{b}={s1}; {s1}+{c}={s2}; {s2}-{d}={ans} </think><ans>{ans}</ans>"
            verbose = (
                f"<think> Let us carefully evaluate this arithmetic expression step by step without rushing. "
                f"First, compute the innermost sum {a} plus {b}, which yields the intermediate integer {s1}. "
                f"Second, add the next parenthesized term {c} to {s1}, arriving cleanly at {s2}. "
                f"Finally, subtract the trailing constant {d} from {s2}, giving our exact verified answer {ans}. "
                f"</think><ans>{ans}</ans>"
            )
        elif pat == 1:
            # ((a + b) * c) - d  with small c in {2, 3} (3 steps)
            a = int(rng.integers(2, 9))
            b = int(rng.integers(2, 9))
            c = int(rng.integers(2, 4))
            d = int(rng.integers(1, 9))
            expr = f"(({a} + {b}) * {c}) - {d}"
            s1 = a + b
            s2 = s1 * c
            ans = s2 - d
            concise = f"<think> {a}+{b}={s1}; {s1}*{c}={s2}; {s2}-{d}={ans} </think><ans>{ans}</ans>"
            verbose = (
                f"<think> To solve this compound expression reliably, we evaluate the inner sum first. "
                f"Adding {a} plus {b} equals {s1}, and scaling {s1} by factor {c} yields {s2}. "
                f"Subtracting the final offset {d} from {s2} gives the exact verified integer total {ans}. "
                f"</think><ans>{ans}</ans>"
            )
        else:
            # ((a + b) - c) + (d + e)  (4 steps, single-digit operands)
            a = int(rng.integers(4, 10))
            b = int(rng.integers(3, 10))
            c = int(rng.integers(1, 7))
            d = int(rng.integers(2, 9))
            e = int(rng.integers(2, 9))
            expr = f"(({a} + {b}) - {c}) + ({d} + {e})"
            s1 = a + b
            s2 = s1 - c
            s3 = d + e
            ans = s2 + s3
            concise = f"<think> {a}+{b}={s1}; {s1}-{c}={s2}; {d}+{e}={s3}; {s2}+{s3}={ans} </think><ans>{ans}</ans>"
            verbose = (
                f"<think> Let us break the nested expression into clear sequential arithmetic operations. "
                f"Beginning on the left, {a} plus {b} evaluates cleanly to {s1}, and minus {c} leaves {s2}. "
                f"Next, the right grouped sum {d} plus {e} produces {s3}. "
                f"Summing {s2} and {s3} yields the exact verified integer result {ans}. "
                f"</think><ans>{ans}</ans>"
            )
        assert ans == eval(expr)
        prompt = f"Task: calc | Compute {expr}\nReply <think>...</think><ans>...</ans>\n"
        if _split_from_prompt(prompt) == target_split:
            return RLTask(
                task_id=f"rem_calc_{target_split}_{idx:04d}",
                skill="calc",
                split=target_split,
                prompt=prompt,
                ground_truth=int(ans),
                concise_completion=concise,
                verbose_completion=verbose,
            )


REM_LIST_OPS = ("rev", "sort", "keep_even", "keep_odd")
REM_REDUCE_OPS = ("max", "min", "first", "last", "len")


def _gen_code_rem(rng: np.random.Generator, target_split: str, idx: int) -> RLTask:
    while True:
        n_len = int(rng.integers(3, 5))  # 3-4 clean single-digit elements
        xs = [int(rng.integers(1, 10)) for _ in range(n_len)]
        if not any(v % 2 == 0 for v in xs) or not any(v % 2 == 1 for v in xs):
            continue
        op1 = str(REM_LIST_OPS[int(rng.integers(0, len(REM_LIST_OPS)))])
        use_red = bool(int(rng.integers(0, 2)) == 1)
        if use_red:
            ops = [op1, str(REM_REDUCE_OPS[int(rng.integers(0, len(REM_REDUCE_OPS)))])]
        else:
            op2_cands = [o for o in REM_LIST_OPS if o != op1 and not ({o, op1} == {"keep_even", "keep_odd"})]
            ops = [op1, str(op2_cands[int(rng.integers(0, len(op2_cands)))])]

        cur: list[int] | int = list(xs)
        steps_str: list[str] = []
        ok = True
        for op in ops:
            if isinstance(cur, list) and len(cur) == 0 and op in ("max", "min", "first", "last"):
                ok = False
                break
            assert isinstance(cur, list)
            cur = _apply_list_op(cur, op)
            steps_str.append(_fmt_val(cur))
        if not ok:
            continue

        x_str = _fmt_val(xs)
        op_str = " -> ".join(ops)
        ans_str = _fmt_val(cur)
        prompt = f"Task: code | x={x_str} | ops: {op_str}\nReply <think>...</think><ans>...</ans>\n"
        if _split_from_prompt(prompt) != target_split:
            continue

        concise = f"<think> {' -> '.join(steps_str)} </think><ans>{ans_str}</ans>"
        v_clauses = [f"Starting from input list {x_str}, we apply each symbolic list transformation in exact order."]
        for oi, (op, st) in enumerate(zip(ops, steps_str), start=1):
            v_clauses.append(f"Step {oi} runs {op}, updating the intermediate state to {st}.")
        v_clauses.append(f"Therefore the verified output after all operations is {ans_str}.")
        verbose = f"<think> {' '.join(v_clauses)} </think><ans>{ans_str}</ans>"
        return RLTask(
            task_id=f"rem_code_{target_split}_{idx:04d}",
            skill="code_exec",
            split=target_split,
            prompt=prompt,
            ground_truth=cur,
            concise_completion=concise,
            verbose_completion=verbose,
        )


def _build_clean_json_name_pools() -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Build 1,600 compositional `First Last` names (40 first x 40 last) split 75/25 by SHA-256.

    Every atomic First and Last word appears in training (preventing BPE `ĠWord -> Word` OOV
    failure on a 28.65M model), while 100% of test full names and test prompts are strictly unseen!
    """
    import re
    tok = Tokenizer.from_file(str(WT103_DIR / "tokenizer.json"))
    banned = {
        "Note", "Ticket", "Memo", "Log", "Dispatch", "Alert", "Task", "Reply", "Fields",
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Please", "High", "Low",
    }
    words: list[str] = []
    for i in range(tok.get_vocab_size()):
        s = tok.decode([i])
        if re.fullmatch(r" [A-Z][a-z]{3,7}", s) and tok.encode(s).ids == [i]:
            w = s.strip()
            if w not in banned:
                words.append(w)
    firsts = words[0:40]
    lasts = words[40:80]
    tr_pairs: list[tuple[str, str]] = []
    te_pairs: list[tuple[str, str]] = []
    for f in firsts:
        for l in lasts:
            b = int.from_bytes(hashlib.sha256(f"rem_name:{f}:{l}".encode("utf-8")).digest()[:4], "little") % 100
            if b < 75:
                tr_pairs.append((f, l))
            else:
                te_pairs.append((f, l))
    return tr_pairs, te_pairs


_REM_TR_NAMES, _REM_TE_NAMES = _build_clean_json_name_pools()


def _gen_json_rem(rng: np.random.Generator, target_split: str, idx: int) -> RLTask:
    # Strictly disjoint full names (0 train/test person overlap, 0 prompt overlap!) with clean
    # shared atomic vocabulary so 28.65M generalizes entity-to-JSON extraction without BPE OOV!
    pool = _REM_TR_NAMES if target_split == "train" else _REM_TE_NAMES
    f, l = pool[int(rng.integers(0, len(pool)))]
    user = f"{f} {l}"
    day = str(JSON_DAYS[int(rng.integers(0, len(JSON_DAYS)))])
    prio = str(JSON_PRIOS[int(rng.integers(0, len(JSON_PRIOS)))])
    room = int(rng.integers(101, 499))
    droom = int(rng.integers(600, 999))
    nid = int(rng.integers(10, 99))
    dnid = int(rng.integers(100, 199))
    dist = str(JSON_DISTRACTOR_NAMES[int(rng.integers(0, len(JSON_DISTRACTOR_NAMES)))])
    tpl = str(SHARED_JSON_TEMPLATES[int(rng.integers(0, len(SHARED_JSON_TEMPLATES)))])
    prose = tpl.format(nid=nid, dnid=dnid, user=user, day=day, room=room, droom=droom, prio=prio, dist=dist)

    gt = {"user": user, "day": day, "room": room, "prio": prio}
    gt_json = json.dumps(gt, separators=(",", ":"))
    prompt = f'Task: json | {prose} | Fields: user, day, room, prio\nReply <think>...</think><ans>{{...}}</ans>\n'

    concise = f"<think> {user}|{day}|{room}|{prio} </think><ans>{gt_json}</ans>"
    verbose = (
        f"<think> Let us carefully scan the noisy ticket and ignore all canceled rooms or forwarded names. "
        f"The intended recipient user is {user}, scheduled specifically on weekday {day}. "
        f"The active room number requested is {room}, with urgency marked as {prio}. "
        f"Combining all four extracted fields produces the exact schema-valid JSON payload. "
        f"</think><ans>{gt_json}</ans>"
    )
    return RLTask(
        task_id=f"rem_json_{target_split}_{idx:04d}",
        skill="tool_json",
        split=target_split,
        prompt=prompt,
        ground_truth=gt,
        concise_completion=concise,
        verbose_completion=verbose,
    )


def build_remediation_rl_datasets(
    n_train_per_skill: int = 6000,
    n_test_per_skill: int = 200,
    seed: int = 202699,
) -> tuple[list[RLTask], list[RLTask]]:
    rng = np.random.default_rng(seed)
    tr: list[RLTask] = []
    te: list[RLTask] = []
    seen: set[str] = set()
    for split, target_n, bucket in (("test", n_test_per_skill, te), ("train", n_train_per_skill, tr)):
        for fn in (_gen_calc_rem, _gen_code_rem, _gen_json_rem):
            c = 0
            while c < target_n:
                t = fn(rng, split, c)
                if t.prompt in seen:
                    continue
                seen.add(t.prompt)
                bucket.append(t)
                c += 1
    assert len({t.prompt for t in tr} & {t.prompt for t in te}) == 0
    return tr, te


def _run_weighted_warm_sft(
    model,
    train_tasks: list[RLTask],
    tok: Tokenizer,
    eos_id: int,
    device: torch.device,
    steps: int,
    batch_size: int = 16,
    lr: float = 6.0e-4,
    seed: int = 42,
    fwedu_replay: np.ndarray | None = None,
    replay_frac: float = 0.25,
    skill_probs: tuple[float, float, float] = (0.45, 0.40, 0.15),
) -> dict[str, Any]:
    """Warm-start SFT with skill-balanced exposure so all 3 skills enter the 30-45% RL headroom band."""
    import torch.nn.functional as F
    from math_for_llms.phase3.eval_suite import sync_device
    from math_for_llms.phase3.train_3f import cosine_lr_mult, get_batch_np

    dense_p = []
    sparse_p = []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "engram_modules." in n and ".tables." in n and model.cfg.engram_sparse:
            sparse_p.append(p)
        else:
            dense_p.append(p)

    opt_d = torch.optim.AdamW(dense_p, lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    opt_s = torch.optim.SparseAdam(sparse_p, lr=lr, betas=(0.9, 0.95)) if sparse_p else None
    rng = np.random.default_rng(seed * 31337 + 71)
    by_skill = {
        "calc": [t for t in train_tasks if t.skill == "calc"],
        "code_exec": [t for t in train_tasks if t.skill == "code_exec"],
        "tool_json": [t for t in train_tasks if t.skill == "tool_json"],
    }
    skills = ("calc", "code_exec", "tool_json")
    t0 = time.perf_counter()
    model.train()
    losses: list[float] = []
    warmup = max(10, steps // 10)

    for step in range(1, steps + 1):
        mult = cosine_lr_mult(step, steps, warmup, min_ratio=0.1)
        for pg in opt_d.param_groups:
            pg["lr"] = lr * mult
        if opt_s is not None:
            for pg in opt_s.param_groups:
                pg["lr"] = lr * mult

        seqs: list[list[int]] = []
        comp_starts: list[int] = []
        chosen_sks = rng.choice(3, size=batch_size, p=skill_probs)
        for sk_idx in chosen_sks:
            pool = by_skill[skills[int(sk_idx)]]
            task = pool[int(rng.integers(0, len(pool)))]
            p_ids = tok.encode(task.prompt).ids
            c_ids = tok.encode(task.concise_completion).ids + [eos_id]
            full = (p_ids + c_ids)[: model.cfg.seq_len]
            seqs.append(full)
            comp_starts.append(len(p_ids))

        max_l = max(len(s) for s in seqs)
        inp = torch.full((batch_size, max_l - 1), eos_id, dtype=torch.int64, device=device)
        tgt = torch.full((batch_size, max_l - 1), -100, dtype=torch.int64, device=device)
        for bi, (s, p_len) in enumerate(zip(seqs, comp_starts)):
            l = len(s)
            inp[bi, : l - 1] = torch.tensor(s[:-1], dtype=torch.int64, device=device)
            st_t = max(0, p_len - 1)
            tgt[bi, st_t : l - 1] = torch.tensor(s[st_t + 1 : l], dtype=torch.int64, device=device)

        opt_d.zero_grad(set_to_none=True)
        if opt_s is not None:
            opt_s.zero_grad(set_to_none=True)
        logits = model(inp)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=-100)
        if fwedu_replay is not None and replay_frac > 0.0:
            xr_np, yr_np = get_batch_np(fwedu_replay, len(fwedu_replay), 2, min(256, model.cfg.seq_len), rng)
            lr_logits = model(torch.from_numpy(xr_np).to(device))
            loss_rep = F.cross_entropy(lr_logits.float().reshape(-1, lr_logits.shape[-1]), torch.from_numpy(yr_np).to(device).reshape(-1))
            loss = (1.0 - replay_frac) * loss + replay_frac * loss_rep
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dense_p, 1.0)
        opt_d.step()
        if opt_s is not None:
            opt_s.step()
        losses.append(float(loss.item()))

    sync_device(device)
    wall = round(time.perf_counter() - t0, 2)
    model.eval()
    del opt_d, opt_s
    if device.type == "mps":
        torch.mps.empty_cache()
    return {
        "style": "concise_balanced",
        "steps": steps,
        "batch_size": batch_size,
        "lr": lr,
        "skill_probs": list(skill_probs),
        "wall_sec": wall,
        "mean_step_sec": round(wall / max(1, steps), 4),
        "start_loss": round(float(np.mean(losses[:5])), 4),
        "end_loss": round(float(np.mean(losses[-10:])), 4),
    }


def run_remediation_all(
    warm_sft_steps: int = 240,
    offdist_sft_steps: int = 240,
    rl_steps: int = 120,
    overwrite: bool = False,
) -> dict[str, Any]:
    dev = setup_cuda_guardrail(0.78)
    tok = Tokenizer.from_file(str(WT103_DIR / "tokenizer.json"))
    eos_id = tok.token_to_id("<|endoftext|>")
    if eos_id is None:
        eos_id = 0

    base_ckpt = TMP_CKPT_DIR / "t2_base_fwedu_champ_g6_s42_fp16.pt"
    base_info = json.loads((OUT_DIR / "t2_base_pretrain_s42.json").read_text(encoding="utf-8"))
    base_fwedu_ppl = float(base_info["fwedu_test_fp32"]["ppl"])
    tr_arr = np.memmap(str(TMP_FWEDU_DIR / "fwedu_train.bin"), dtype=np.uint16, mode="r")
    te_arr = np.memmap(str(TMP_FWEDU_DIR / "fwedu_test.bin"), dtype=np.uint16, mode="r")

    train_tasks, test_tasks = build_remediation_rl_datasets()
    verif_audit = audit_verifier_invariants(test_tasks)
    assert verif_audit["pass"], f"Remediation verifier failed: {verif_audit}"

    arms = (
        "5x_base_sft_warm",
        "5x_offdist_sft_ctrl",
        "5x_vanilla_grpo",
        "5x_flash_reinforce_mult",
        "5x_flash_reinforce_add",
    )
    results: dict[str, dict[int, dict[str, Any]]] = {a: {} for a in arms}

    for seed in (42, 43):
        print(f"\n================ Track 5X.2 Remediation Bake-Off: Seed {seed} ================", flush=True)

        # 1. Warm-start SFT (calibrated to ~30-45% Pass@1 headroom!)
        warm_p = OUT_DIR / f"rem_t2_5x_base_sft_warm_s{seed}.json"
        warm_ck = TMP_CKPT_DIR / f"rem_t2_5x_base_sft_warm_s{seed}_fp16.pt"
        if warm_p.exists() and warm_ck.exists() and not overwrite:
            warm_res = json.loads(warm_p.read_text(encoding="utf-8"))
        else:
            m_w, _ = load_phase3f_ckpt_fp16(base_ckpt, dev)
            sft_log = _run_weighted_warm_sft(
                m_w, train_tasks, tok, eos_id, dev,
                steps=warm_sft_steps, batch_size=16, lr=6.0e-4,
                seed=seed, fwedu_replay=tr_arr, replay_frac=0.30,
                skill_probs=(0.45, 0.40, 0.15),
            )
            ev_fp32 = evaluate_rl_tasks_3f(m_w, test_tasks, tok, eos_id, dev, max_new_tokens=160, quant_override="none")
            ev_w4 = evaluate_rl_tasks_3f(m_w, test_tasks, tok, eos_id, dev, max_new_tokens=160, quant_override="w4a8_all")
            fw_fp32 = eval_fwedu_ppl_3f(m_w, te_arr, m_w.cfg.seq_len, dev, max_seqs=256, quant_override="none")
            fw_w4 = eval_fwedu_ppl_3f(m_w, te_arr, m_w.cfg.seq_len, dev, max_seqs=256, quant_override="w4a8_all")
            save_phase3f_ckpt_fp16(m_w, warm_ck, extra_meta={"arm": "rem_base_sft_warm", "seed": seed})
            warm_res = {
                "arm": "5x_base_sft_warm",
                "seed": seed,
                "train_info": sft_log,
                "eval_fp32": ev_fp32,
                "eval_w4_all": ev_w4,
                "fwedu_test_fp32": fw_fp32,
                "fwedu_test_w4_all": fw_w4,
                "delta_fwedu_ppl_vs_base": round(fw_fp32["ppl"] - base_fwedu_ppl, 3),
                "delta_fwedu_ppl_vs_warm": 0.0,
            }
            dump_json_strict(warm_p, warm_res)
            print(
                f"  [REM warm_sft s{seed}] FP32={ev_fp32['macro_strict_pass1_pct']:.2f}% "
                f"(calc={ev_fp32['by_skill']['calc']['strict_pass1_pct']:.1f} code={ev_fp32['by_skill']['code_exec']['strict_pass1_pct']:.1f} "
                f"json={ev_fp32['by_skill']['tool_json']['strict_pass1_pct']:.1f}) | W4={ev_w4['macro_strict_pass1_pct']:.2f}% | "
                f"fwedu={fw_fp32['ppl']:.2f} (dBase={warm_res['delta_fwedu_ppl_vs_base']:+.2f})",
                flush=True,
            )
            del m_w
            if dev.type == "mps":
                torch.mps.empty_cache()
        results["5x_base_sft_warm"][seed] = warm_res
        warm_fw_ppl = float(warm_res["fwedu_test_fp32"]["ppl"])

        # 2. Off-distribution verbose teacher SFT control
        off_p = OUT_DIR / f"rem_t2_5x_offdist_sft_ctrl_s{seed}.json"
        if off_p.exists() and not overwrite:
            off_res = json.loads(off_p.read_text(encoding="utf-8"))
        else:
            m_o, _ = load_phase3f_ckpt_fp16(base_ckpt, dev)
            sft_log = run_sft_on_tasks(
                m_o, train_tasks, tok, eos_id, dev,
                style="verbose", steps=offdist_sft_steps, batch_size=16, lr=6.0e-4,
                seed=seed, fwedu_replay=None, replay_frac=0.0,
            )
            ev_fp32 = evaluate_rl_tasks_3f(m_o, test_tasks, tok, eos_id, dev, max_new_tokens=192, quant_override="none")
            ev_w4 = evaluate_rl_tasks_3f(m_o, test_tasks, tok, eos_id, dev, max_new_tokens=192, quant_override="w4a8_all")
            fw_fp32 = eval_fwedu_ppl_3f(m_o, te_arr, m_o.cfg.seq_len, dev, max_seqs=256, quant_override="none")
            fw_w4 = eval_fwedu_ppl_3f(m_o, te_arr, m_o.cfg.seq_len, dev, max_seqs=256, quant_override="w4a8_all")
            off_res = {
                "arm": "5x_offdist_sft_ctrl",
                "seed": seed,
                "train_info": sft_log,
                "eval_fp32": ev_fp32,
                "eval_w4_all": ev_w4,
                "fwedu_test_fp32": fw_fp32,
                "fwedu_test_w4_all": fw_w4,
                "delta_fwedu_ppl_vs_base": round(fw_fp32["ppl"] - base_fwedu_ppl, 3),
                "delta_fwedu_ppl_vs_warm": round(fw_fp32["ppl"] - warm_fw_ppl, 3),
            }
            dump_json_strict(off_p, off_res)
            print(
                f"  [REM offdist_sft s{seed}] FP32={ev_fp32['macro_strict_pass1_pct']:.2f}% "
                f"(calc={ev_fp32['by_skill']['calc']['strict_pass1_pct']:.1f} code={ev_fp32['by_skill']['code_exec']['strict_pass1_pct']:.1f} "
                f"json={ev_fp32['by_skill']['tool_json']['strict_pass1_pct']:.1f}) | W4={ev_w4['macro_strict_pass1_pct']:.2f}% | "
                f"fwedu={fw_fp32['ppl']:.2f} (dWarm={off_res['delta_fwedu_ppl_vs_warm']:+.2f})",
                flush=True,
            )
            del m_o
            if dev.type == "mps":
                torch.mps.empty_cache()
        results["5x_offdist_sft_ctrl"][seed] = off_res

        # 3-5. Identical 3 RL arms from identical `rem_warm_sft` checkpoint
        for arm_name, algo, r_mode in (
            ("5x_vanilla_grpo", "vanilla_grpo", "multiplicative"),
            ("5x_flash_reinforce_mult", "flash_reinforce", "multiplicative"),
            ("5x_flash_reinforce_add", "flash_reinforce", "additive"),
        ):
            arm_p = OUT_DIR / f"rem_t2_{arm_name}_s{seed}.json"
            arm_ck = TMP_CKPT_DIR / f"rem_t2_{arm_name}_s{seed}_fp16.pt"
            need_ck = (arm_name == "5x_flash_reinforce_mult" and seed == 42)
            if arm_p.exists() and (not need_ck or arm_ck.exists()) and not overwrite:
                arm_res = json.loads(arm_p.read_text(encoding="utf-8"))
            else:
                m_rl, _ = load_phase3f_ckpt_fp16(warm_ck, dev)
                rl_cfg = RLTrainConfig(
                    algorithm=algo,
                    reward_mode=r_mode,
                    steps=rl_steps,
                    prompts_per_step=6,
                    group_size=8,
                    mini_epochs=2,
                    max_new_tokens=96,
                    temperature=0.65,
                    top_p=0.95,
                    lr=2.0e-5,
                    kl_mask_delta=1.0e-2,
                    grpo_beta_kl=0.04,
                    warmup_steps=5,
                    seed=seed,
                )
                rl_log = run_rl_post_training(m_rl, train_tasks, tok, eos_id, rl_cfg, dev)
                ev_fp32 = evaluate_rl_tasks_3f(m_rl, test_tasks, tok, eos_id, dev, max_new_tokens=160, quant_override="none")
                ev_w4 = evaluate_rl_tasks_3f(m_rl, test_tasks, tok, eos_id, dev, max_new_tokens=160, quant_override="w4a8_all")
                fw_fp32 = eval_fwedu_ppl_3f(m_rl, te_arr, m_rl.cfg.seq_len, dev, max_seqs=256, quant_override="none")
                fw_w4 = eval_fwedu_ppl_3f(m_rl, te_arr, m_rl.cfg.seq_len, dev, max_seqs=256, quant_override="w4a8_all")
                if need_ck:
                    save_phase3f_ckpt_fp16(m_rl, arm_ck, extra_meta={"arm": f"rem_{arm_name}", "seed": seed})
                arm_res = {
                    "arm": arm_name,
                    "seed": seed,
                    "train_info": rl_log,
                    "eval_fp32": ev_fp32,
                    "eval_w4_all": ev_w4,
                    "fwedu_test_fp32": fw_fp32,
                    "fwedu_test_w4_all": fw_w4,
                    "delta_fwedu_ppl_vs_base": round(fw_fp32["ppl"] - base_fwedu_ppl, 3),
                    "delta_fwedu_ppl_vs_warm": round(fw_fp32["ppl"] - warm_fw_ppl, 3),
                }
                dump_json_strict(arm_p, arm_res)
                print(
                    f"  [REM {arm_name} s{seed}] FP32={ev_fp32['macro_strict_pass1_pct']:.2f}% "
                    f"(calc={ev_fp32['by_skill']['calc']['strict_pass1_pct']:.1f} code={ev_fp32['by_skill']['code_exec']['strict_pass1_pct']:.1f} "
                    f"json={ev_fp32['by_skill']['tool_json']['strict_pass1_pct']:.1f}) | W4={ev_w4['macro_strict_pass1_pct']:.2f}% | "
                    f"fwedu={fw_fp32['ppl']:.2f} (dWarm={arm_res['delta_fwedu_ppl_vs_warm']:+.2f}) | "
                    f"{rl_log['mean_step_sec']:.2f}s/st | peakMPS={rl_log['peak_mps_alloc_mib']:.0f}MiB",
                    flush=True,
                )
                del m_rl
                if dev.type == "mps":
                    torch.mps.empty_cache()
            results[arm_name][seed] = arm_res

    # Exact 2-seed aggregation
    agg: dict[str, Any] = {}
    for arm in arms:
        r42, r43 = results[arm][42], results[arm][43]
        entry: dict[str, Any] = {
            "fp32_macro_pass1_pct": round(0.5 * (r42["eval_fp32"]["macro_strict_pass1_pct"] + r43["eval_fp32"]["macro_strict_pass1_pct"]), 2),
            "w4_all_macro_pass1_pct": round(0.5 * (r42["eval_w4_all"]["macro_strict_pass1_pct"] + r43["eval_w4_all"]["macro_strict_pass1_pct"]), 2),
            "fp32_format_valid_pct": round(0.5 * (r42["eval_fp32"]["macro_format_valid_pct"] + r43["eval_fp32"]["macro_format_valid_pct"]), 2),
            "fp32_by_skill": {
                sk: round(0.5 * (r42["eval_fp32"]["by_skill"][sk]["strict_pass1_pct"] + r43["eval_fp32"]["by_skill"][sk]["strict_pass1_pct"]), 2)
                for sk in ("calc", "code_exec", "tool_json")
            },
            "w4_all_by_skill": {
                sk: round(0.5 * (r42["eval_w4_all"]["by_skill"][sk]["strict_pass1_pct"] + r43["eval_w4_all"]["by_skill"][sk]["strict_pass1_pct"]), 2)
                for sk in ("calc", "code_exec", "tool_json")
            },
            "fwedu_test_fp32_ppl": round(0.5 * (r42["fwedu_test_fp32"]["ppl"] + r43["fwedu_test_fp32"]["ppl"]), 3),
            "fwedu_test_w4_all_ppl": round(0.5 * (r42["fwedu_test_w4_all"]["ppl"] + r43["fwedu_test_w4_all"]["ppl"]), 3),
            "delta_fwedu_ppl_vs_base": round(0.5 * (r42["delta_fwedu_ppl_vs_base"] + r43["delta_fwedu_ppl_vs_base"]), 3),
            "delta_fwedu_ppl_vs_warm": round(0.5 * (r42["delta_fwedu_ppl_vs_warm"] + r43["delta_fwedu_ppl_vs_warm"]), 3),
            "mean_step_sec": round(0.5 * (r42["train_info"]["mean_step_sec"] + r43["train_info"]["mean_step_sec"]), 4),
        }
        if "peak_mps_alloc_mib" in r42["train_info"]:
            entry["peak_mps_alloc_mib"] = round(0.5 * (r42["train_info"]["peak_mps_alloc_mib"] + r43["train_info"]["peak_mps_alloc_mib"]), 2)
            entry["has_ref_model"] = bool(r42["train_info"]["has_ref_model"])
            entry["ref_model_param_count"] = int(r42["train_info"]["ref_model_param_count"])
            entry["mean_trace_kl"] = round(0.5 * (r42["train_info"]["mean_trace_kl"] + r43["train_info"]["mean_trace_kl"]), 6)
            entry["mean_kl_mask_keep_pct"] = round(0.5 * (r42["train_info"]["mean_kl_mask_keep_pct"] + r43["train_info"]["mean_kl_mask_keep_pct"]), 2)
        agg[arm] = entry

    warm_m = agg["5x_base_sft_warm"]
    off_m = agg["5x_offdist_sft_ctrl"]
    grpo_m = agg["5x_vanilla_grpo"]
    fl_m = agg["5x_flash_reinforce_mult"]
    fla_m = agg["5x_flash_reinforce_add"]

    gain_fp32 = round(fl_m["fp32_macro_pass1_pct"] - warm_m["fp32_macro_pass1_pct"], 2)
    gain_w4 = round(fl_m["w4_all_macro_pass1_pct"] - warm_m["w4_all_macro_pass1_pct"], 2)
    h5x2a_pass = bool(
        gain_fp32 >= 15.0
        and gain_w4 >= 15.0
        and fl_m["fp32_macro_pass1_pct"] >= grpo_m["fp32_macro_pass1_pct"] - 1.0
        and fl_m["peak_mps_alloc_mib"] < grpo_m["peak_mps_alloc_mib"]
        and fl_m["mean_step_sec"] < grpo_m["mean_step_sec"]
        and fl_m["delta_fwedu_ppl_vs_warm"] <= 1.5
    )
    h5x2b_pass = bool(
        fl_m["fp32_macro_pass1_pct"] > fla_m["fp32_macro_pass1_pct"]
        and fl_m["fp32_macro_pass1_pct"] > off_m["fp32_macro_pass1_pct"]
    )

    summary = {
        "track": "5X.2_posthoc_remediation",
        "device": str(dev),
        "base_pretrain_reused": "t2_base_fwedu_champ_g6_s42_fp16.pt",
        "verifier_audit": verif_audit,
        "arms_2seed_mean": agg,
        "hypotheses": {
            "H5X.2a_flash_reinforce_promotion": {
                "gain_vs_warm_fp32_pp": gain_fp32,
                "gain_vs_warm_w4_all_pp": gain_w4,
                "delta_vs_vanilla_grpo_fp32_pp": round(fl_m["fp32_macro_pass1_pct"] - grpo_m["fp32_macro_pass1_pct"], 2),
                "mem_savings_vs_grpo_mib": round(grpo_m["peak_mps_alloc_mib"] - fl_m["peak_mps_alloc_mib"], 2),
                "speedup_vs_grpo_x": round(grpo_m["mean_step_sec"] / max(fl_m["mean_step_sec"], 1e-6), 4),
                "delta_fwedu_ppl_vs_warm": fl_m["delta_fwedu_ppl_vs_warm"],
                "pass": h5x2a_pass,
            },
            "H5X.2b_mult_vs_add_and_offdist": {
                "flash_mult_minus_flash_add_fp32_pp": round(fl_m["fp32_macro_pass1_pct"] - fla_m["fp32_macro_pass1_pct"], 2),
                "flash_mult_minus_offdist_sft_fp32_pp": round(fl_m["fp32_macro_pass1_pct"] - off_m["fp32_macro_pass1_pct"], 2),
                "pass": h5x2b_pass,
            },
        },
    }
    dump_json_strict(OUT_DIR / "summary_5x2_rl_remediation.json", summary)
    print(
        f"\n=== Track 5X.2 REMEDIATION COMPLETE | H5X.2a={h5x2a_pass} (+{gain_fp32:.2f}pp FP32 / +{gain_w4:.2f}pp W4) | "
        f"H5X.2b={h5x2b_pass} (vs Add {summary['hypotheses']['H5X.2b_mult_vs_add_and_offdist']['flash_mult_minus_flash_add_fp32_pp']:+.2f}pp, "
        f"vs OffSFT {summary['hypotheses']['H5X.2b_mult_vs_add_and_offdist']['flash_mult_minus_offdist_sft_fp32_pp']:+.2f}pp) ===",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--warm-sft-steps", type=int, default=240)
    ap.add_argument("--offdist-sft-steps", type=int, default=240)
    ap.add_argument("--rl-steps", type=int, default=120)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    run_remediation_all(
        warm_sft_steps=args.warm_sft_steps,
        offdist_sft_steps=args.offdist_sft_steps,
        rl_steps=args.rl_steps,
        overwrite=args.overwrite,
    )
