"""Phase 5.5 — Gate 5X Track 5X.2: Verifiable 3-Skill Micro-RL Task Suite & Programmatic Verifier.

Provides 3 crisp, programmatically verifiable short-horizon micro-skills (`600` strictly held-out
test tasks total: `200` each) with ZERO train/test prompt overlap and exact `Oracle=1 / NOP=0`
programmatic Python verification:
  1. `calc`      — 3-5 step integer arithmetic with parentheses & scratchpad (`<think>...</think><ans>...</ans>`).
  2. `code_exec` — Deterministic 2-3 composed symbolic list transformations (`rev`, `sort`,
                   `keep_even`, `keep_odd`, `add1`, `sub1`, `sum`, `len`, `max`, `min`, `first`, `last`).
  3. `tool_json` — Structured JSON tool-call extraction from noisy prose with distractors
                   (`valid_json_schema * exact_fields` multiplicative gating!).

Supports BOTH:
  - Concise in-distribution warm-start SFT traces (`5x_base_sft_warm`)
  - Verbose off-distribution teacher SFT traces (`5x_offdist_sft_ctrl`) — 100% valid format &
    100% ground-truth correct answers, but long multi-sentence prose reasoning style directly
    testing `Skill2Env`'s off-distribution / cross-family SFT warning!
  - Multiplicative reward gating (`R = R_format * R_correct`) vs Additive partial-credit rubric
    (`R = 0.3 * R_format + 0.7 * R_correct`) directly testing `Skill2Env`'s reward-hacking warning!
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Strict Train / Test Disjoint Entities & Names for `tool_json`
# ---------------------------------------------------------------------------

JSON_TRAIN_NAMES = [
    "Elena Park", "Marcus Cole", "Nadia Shaw", "David Ortiz", "Claire Reed",
    "Victor Chen", "Hannah Ross", "Samuel Price", "Olivia Brooks", "Lucas Ward",
    "Maya Patel", "Daniel Kim", "Sophia Bell", "Owen Myers", "Grace Cruz",
    "Ethan Ross", "Chloe Ford", "Liam Hayes", "Zoe Grant", "Noah Webb",
    "Amina Diallo", "Mateo Silva", "Tessa Walsh", "Julian Long", "Priya Nair",
    "Caleb Stone", "Freya Holm", "Rafael Diaz", "Naomi Cho", "Arthur Dean",
    "Sienna Fox", "Gavin Hart", "Leila Khan", "Miles Perry", "Audrey Tate",
    "Felix Baum", "Iris Novak", "Roman Kent", "Ruby Frost", "Jasper Lane",
]
JSON_TEST_NAMES = [
    "Kira Vance", "Declan Quinn", "Yara Mansour", "Tobias Lind", "Maren Solis",
    "Cyrus Drake", "Talia Greer", "Soren Halvors", "Anika Bose", "Dorian Pike",
    "Esme Laurent", "Bram Kowalski", "Noor Haddad", "Callum Briggs", "Veda Rao",
    "Hector Salas", "Ingrid Holm", "Ronan Walsh", "Selene Ortiz", "Gideon Moss",
]
JSON_DISTRACTOR_NAMES = [
    "Sam", "Alex", "Jordan", "Casey", "Morgan", "Riley", "Taylor", "Avery",
]
JSON_DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
JSON_PRIOS = ["low", "medium", "high", "urgent"]

JSON_TRAIN_TEMPLATES = [
    'Note #{nid}: Please book a sync for {user} on {day} in room {room} (priority {prio}); ignore draft #{dnid}.',
    'Ticket #{nid} from {dist}: schedule {user} in room {room} on {day}, prio {prio} (old room {droom} canceled).',
    'Memo #{nid}: assign {user} to room {room} for {day} with {prio} priority; forwarded by {dist}.',
    'Log #{nid}: {user} requested room {room} on {day} [priority: {prio}]; disregard room {droom}.',
]
JSON_TEST_TEMPLATES = [
    'Dispatch #{nid}: reserve room {room} on {day} for {user} with {prio} urgency; skip canceled room {droom} from {dist}.',
    'Alert #{nid} (cc {dist}): confirm {user} on {day} at room {room}, priority={prio}; drop ticket #{dnid}.',
]

STRICT_TAG_RE = re.compile(r"^\s*<think>([^<]+)</think>\s*<ans>([^<]+)</ans>\s*$", re.DOTALL)
LOOSE_ANS_RE = re.compile(r"<ans>([^<]+)</ans>", re.DOTALL)


@dataclass(frozen=True)
class RLTask:
    task_id: str
    skill: str                  # "calc" | "code_exec" | "tool_json"
    split: str                  # "train" | "test"
    prompt: str
    ground_truth: Any           # int | list[int] | dict[str, Any]
    concise_completion: str     # concise in-distribution target
    verbose_completion: str     # verbose off-distribution teacher target (100% valid & exact!)


def _split_from_prompt(prompt: str) -> str:
    """Deterministic SHA-256 hash bucket ensuring zero train/test collision."""
    b = int.from_bytes(hashlib.sha256(prompt.encode("utf-8")).digest()[:4], "little") % 100
    return "test" if b < 20 else "train"


# ---------------------------------------------------------------------------
# Skill 1: `calc` (3-5 Step Integer Arithmetic with Parentheses)
# ---------------------------------------------------------------------------

def _gen_calc_one(rng: np.random.Generator, target_split: str, idx: int) -> RLTask:
    while True:
        pattern = int(rng.integers(0, 4))
        if pattern == 0:
            # ((a + b) * c) - d  (3 steps)
            a = int(rng.integers(3, 25))
            b = int(rng.integers(3, 25))
            c = int(rng.integers(2, 8))
            d = int(rng.integers(4, 35))
            expr = f"(({a} + {b}) * {c}) - {d}"
            s1 = a + b
            s2 = s1 * c
            ans = s2 - d
            concise = f"<think> {a}+{b}={s1}; {s1}*{c}={s2}; {s2}-{d}={ans} </think><ans>{ans}</ans>"
            verbose = (
                f"<think> Let us carefully evaluate the given arithmetic expression step by step. "
                f"First, inspect the innermost parenthetical sum of {a} and {b}, which evaluates cleanly to {s1}. "
                f"Next, multiply that intermediate subtotal {s1} by the outer factor {c} to produce {s2}. "
                f"Finally, subtract the trailing constant {d} from {s2}, giving a verified final value of {ans}. "
                f"</think><ans>{ans}</ans>"
            )
        elif pattern == 1:
            # (a + b) * c - (d + e)  (4 steps)
            a = int(rng.integers(3, 22))
            b = int(rng.integers(3, 22))
            c = int(rng.integers(2, 7))
            d = int(rng.integers(3, 22))
            e = int(rng.integers(3, 22))
            expr = f"(({a} + {b}) * {c}) - ({d} + {e})"
            s1 = a + b
            s2 = s1 * c
            s3 = d + e
            ans = s2 - s3
            concise = f"<think> {a}+{b}={s1}; {s1}*{c}={s2}; {d}+{e}={s3}; {s2}-{s3}={ans} </think><ans>{ans}</ans>"
            verbose = (
                f"<think> We begin by breaking the compound expression into balanced sub-expressions. "
                f"On the left side, adding {a} and {b} yields {s1}, and scaling {s1} by {c} produces {s2}. "
                f"On the right side, the grouped sum of {d} plus {e} equals {s3}. "
                f"Taking the difference {s2} minus {s3} yields the exact integer answer {ans}. "
                f"</think><ans>{ans}</ans>"
            )
        elif pattern == 2:
            # (a * b) + (c * d) - e  (4 steps)
            a = int(rng.integers(2, 12))
            b = int(rng.integers(2, 9))
            c = int(rng.integers(2, 12))
            d = int(rng.integers(2, 9))
            e = int(rng.integers(5, 30))
            expr = f"(({a} * {b}) + ({c} * {d})) - {e}"
            s1 = a * b
            s2 = c * d
            s3 = s1 + s2
            ans = s3 - e
            concise = f"<think> {a}*{b}={s1}; {c}*{d}={s2}; {s1}+{s2}={s3}; {s3}-{e}={ans} </think><ans>{ans}</ans>"
            verbose = (
                f"<think> To compute this expression accurately without mental shortcuts, evaluate each product first. "
                f"The first product {a} times {b} gives {s1}, while the second product {c} times {d} gives {s2}. "
                f"Summing both products gives {s1} plus {s2} equals {s3}. "
                f"Subtracting the final offset {e} from {s3} produces the exact result {ans}. "
                f"</think><ans>{ans}</ans>"
            )
        else:
            # ((a - b) + (c * d)) + e  (4 steps)
            a = int(rng.integers(15, 40))
            b = int(rng.integers(3, 14))
            c = int(rng.integers(2, 10))
            d = int(rng.integers(2, 9))
            e = int(rng.integers(3, 25))
            expr = f"(({a} - {b}) + ({c} * {d})) + {e}"
            s1 = a - b
            s2 = c * d
            s3 = s1 + s2
            ans = s3 + e
            concise = f"<think> {a}-{b}={s1}; {c}*{d}={s2}; {s1}+{s2}={s3}; {s3}+{e}={ans} </think><ans>{ans}</ans>"
            verbose = (
                f"<think> Let us solve every nested operation in strict left-to-right order of precedence. "
                f"First, subtracting {b} from {a} leaves {s1}. "
                f"Second, multiplying {c} by {d} produces {s2}. "
                f"Combining {s1} and {s2} gives {s3}, and adding the outer term {e} arrives at {ans}. "
                f"</think><ans>{ans}</ans>"
            )

        assert ans == eval(expr)  # exact programmatic oracle
        prompt = f"Task: calc | Compute {expr}\nReply <think>...</think><ans>...</ans>\n"
        if _split_from_prompt(prompt) == target_split:
            return RLTask(
                task_id=f"calc_{target_split}_{idx:04d}",
                skill="calc",
                split=target_split,
                prompt=prompt,
                ground_truth=int(ans),
                concise_completion=concise,
                verbose_completion=verbose,
            )


# ---------------------------------------------------------------------------
# Skill 2: `code_exec` (2-3 Composed Deterministic Symbolic List Ops)
# ---------------------------------------------------------------------------

LIST_OPS = ("rev", "sort", "keep_even", "keep_odd", "add1", "sub1")
REDUCE_OPS = ("sum", "len", "max", "min", "first", "last")


def _apply_list_op(xs: list[int], op: str) -> list[int] | int:
    if op == "rev":
        return list(reversed(xs))
    if op == "sort":
        return sorted(xs)
    if op == "keep_even":
        return [v for v in xs if v % 2 == 0]
    if op == "keep_odd":
        return [v for v in xs if v % 2 != 0]
    if op == "add1":
        return [v + 1 for v in xs]
    if op == "sub1":
        return [v - 1 for v in xs]
    if op == "sum":
        return int(sum(xs))
    if op == "len":
        return int(len(xs))
    if op == "max":
        return int(max(xs))
    if op == "min":
        return int(min(xs))
    if op == "first":
        return int(xs[0])
    if op == "last":
        return int(xs[-1])
    raise ValueError(f"Unknown op: {op}")


def _fmt_val(v: list[int] | int) -> str:
    if isinstance(v, list):
        return "[" + ",".join(str(x) for x in v) + "]"
    return str(int(v))


def _gen_code_one(rng: np.random.Generator, target_split: str, idx: int) -> RLTask:
    while True:
        n_len = int(rng.integers(4, 7))
        xs = [int(rng.integers(2, 18)) for _ in range(n_len)]
        # Guarantee at least one even and one odd so filter never produces empty list before reduce
        if not any(v % 2 == 0 for v in xs) or not any(v % 2 == 1 for v in xs):
            continue
        op1 = str(LIST_OPS[int(rng.integers(0, len(LIST_OPS)))])
        op2_cands = [o for o in LIST_OPS if o != op1 and not ({o, op1} == {"keep_even", "keep_odd"})]
        op2 = str(op2_cands[int(rng.integers(0, len(op2_cands)))])
        use_reduce = bool(int(rng.integers(0, 2)) == 1)
        ops = [op1, op2]
        if use_reduce:
            ops.append(str(REDUCE_OPS[int(rng.integers(0, len(REDUCE_OPS)))]))

        cur: list[int] | int = list(xs)
        steps_str: list[str] = []
        valid = True
        for op in ops:
            if isinstance(cur, list) and len(cur) == 0 and op in ("max", "min", "first", "last"):
                valid = False
                break
            assert isinstance(cur, list)
            cur = _apply_list_op(cur, op)
            steps_str.append(_fmt_val(cur))
        if not valid:
            continue

        x_str = _fmt_val(xs)
        op_str = " -> ".join(ops)
        ans_str = _fmt_val(cur)
        prompt = f"Task: code | x={x_str} | ops: {op_str}\nReply <think>...</think><ans>...</ans>\n"
        if _split_from_prompt(prompt) != target_split:
            continue

        concise = f"<think> {' -> '.join(steps_str)} </think><ans>{ans_str}</ans>"
        v_clauses = [f"Starting from the input list {x_str}, we execute the requested pipeline sequentially."]
        for oi, (op, st) in enumerate(zip(ops, steps_str), start=1):
            v_clauses.append(f"Step {oi} applies operation {op}, transforming the working state into {st}.")
        v_clauses.append(f"Therefore the verified terminal output of this transformation chain is {ans_str}.")
        verbose = f"<think> {' '.join(v_clauses)} </think><ans>{ans_str}</ans>"

        return RLTask(
            task_id=f"code_{target_split}_{idx:04d}",
            skill="code_exec",
            split=target_split,
            prompt=prompt,
            ground_truth=cur,
            concise_completion=concise,
            verbose_completion=verbose,
        )


# ---------------------------------------------------------------------------
# Skill 3: `tool_json` (Structured JSON Tool-Call Extraction from Noisy Prose)
# ---------------------------------------------------------------------------

def _gen_json_one(rng: np.random.Generator, target_split: str, idx: int) -> RLTask:
    names = JSON_TRAIN_NAMES if target_split == "train" else JSON_TEST_NAMES
    tpls = JSON_TRAIN_TEMPLATES if target_split == "train" else JSON_TEST_TEMPLATES
    user = str(names[int(rng.integers(0, len(names)))])
    day = str(JSON_DAYS[int(rng.integers(0, len(JSON_DAYS)))])
    prio = str(JSON_PRIOS[int(rng.integers(0, len(JSON_PRIOS)))])
    room = int(rng.integers(101, 499)) if target_split == "train" else int(rng.integers(501, 899))
    droom = int(rng.integers(900, 999))
    nid = int(rng.integers(10, 99))
    dnid = int(rng.integers(100, 199))
    dist = str(JSON_DISTRACTOR_NAMES[int(rng.integers(0, len(JSON_DISTRACTOR_NAMES)))])
    tpl = str(tpls[int(rng.integers(0, len(tpls)))])
    prose = tpl.format(nid=nid, dnid=dnid, user=user, day=day, room=room, droom=droom, prio=prio, dist=dist)

    gt = {"user": user, "day": day, "room": room, "prio": prio}
    gt_json = json.dumps(gt, separators=(",", ":"))
    prompt = f'Task: json | {prose} | Fields: user, day, room, prio\nReply <think>...</think><ans>{{...}}</ans>\n'

    concise = f"<think> {user}|{day}|{room}|{prio} </think><ans>{gt_json}</ans>"
    verbose = (
        f"<think> Let us carefully parse the noisy message and filter out all distractor references. "
        f"Ignoring any forwarded names or canceled rooms, the target recipient user is {user}. "
        f"The scheduled weekday stated in the request is {day}, assigned specifically to active room {room}. "
        f"Finally, the requested urgency level is {prio}, so we assemble the strict four-key JSON object accordingly. "
        f"</think><ans>{gt_json}</ans>"
    )
    return RLTask(
        task_id=f"json_{target_split}_{idx:04d}",
        skill="tool_json",
        split=target_split,
        prompt=prompt,
        ground_truth=gt,
        concise_completion=concise,
        verbose_completion=verbose,
    )


def build_rl_task_datasets(
    n_train_per_skill: int = 1200,
    n_test_per_skill: int = 200,
    seed: int = 202659,
) -> tuple[list[RLTask], list[RLTask]]:
    """Build strictly disjoint train (`3,600`) and held-out test (`600`: 200 each) 3-skill datasets."""
    rng = np.random.default_rng(seed)
    train_tasks: list[RLTask] = []
    test_tasks: list[RLTask] = []
    seen_prompts: set[str] = set()

    for split, target_n, bucket in (("test", n_test_per_skill, test_tasks), ("train", n_train_per_skill, train_tasks)):
        for gen_fn in (_gen_calc_one, _gen_code_one, _gen_json_one):
            cnt = 0
            while cnt < target_n:
                t = gen_fn(rng, split, cnt)
                if t.prompt in seen_prompts:
                    continue
                seen_prompts.add(t.prompt)
                bucket.append(t)
                cnt += 1

    # Strict disjointness check
    tr_p = {t.prompt for t in train_tasks}
    te_p = {t.prompt for t in test_tasks}
    assert len(tr_p & te_p) == 0, "FATAL: train/test prompt overlap detected!"
    assert len(test_tasks) == 3 * n_test_per_skill
    return train_tasks, test_tasks


# ---------------------------------------------------------------------------
# Exact Programmatic Python Verifier (Oracle=1 / NOP=0, Multiplicative vs Additive)
# ---------------------------------------------------------------------------

def _parse_int_list_or_int(raw: str) -> list[int] | int | None:
    s = raw.strip()
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        parts = [p.strip() for p in inner.split(",")]
        if all(re.fullmatch(r"-?\d+", p) for p in parts):
            return [int(p) for p in parts]
    return None


def verify_completion(task: RLTask, completion: str) -> dict[str, float]:
    """Verify a model completion strictly against `task`.

    Returns:
      - `r_format` : 1.0 iff strict `<think>...</think><ans>...</ans>` tags (plus valid 4-key JSON
                     schema for `tool_json`, or valid parseable type for `calc`/`code_exec`), else 0.0.
      - `r_correct`: 1.0 iff extracted answer matches exact ground truth (allows fallback extraction
                     only for additive rubric diagnostic; strict pass ALWAYS requires `r_format == 1`).
      - `r_mult`   : `r_format * r_correct` (strict end-to-end Pass@1 and `FlashREINFORCE` gate!).
      - `r_add`    : `0.3 * r_format + 0.7 * r_correct` (additive partial-credit ablation!).
    """
    m_strict = STRICT_TAG_RE.match(completion)
    ans_str: str | None = None
    tag_ok = False
    if m_strict is not None:
        think_body = m_strict.group(1).strip()
        ans_body = m_strict.group(2).strip()
        if len(think_body) > 0 and len(ans_body) > 0:
            tag_ok = True
            ans_str = ans_body
    else:
        m_loose = LOOSE_ANS_RE.search(completion)
        if m_loose is not None:
            ans_str = m_loose.group(1).strip()

    r_format = 0.0
    r_correct = 0.0

    if task.skill == "calc":
        if tag_ok and ans_str is not None and re.fullmatch(r"-?\d+", ans_str):
            r_format = 1.0
            if int(ans_str) == int(task.ground_truth):
                r_correct = 1.0
        elif ans_str is not None and re.fullmatch(r"-?\d+", ans_str):
            if int(ans_str) == int(task.ground_truth):
                r_correct = 1.0
        else:
            # Fallback last integer (only credits r_correct in additive rubric; r_format stays 0!)
            nums = re.findall(r"-?\d+", completion)
            if nums and int(nums[-1]) == int(task.ground_truth):
                r_correct = 1.0

    elif task.skill == "code_exec":
        parsed = _parse_int_list_or_int(ans_str) if ans_str is not None else None
        if tag_ok and parsed is not None:
            r_format = 1.0
            if type(parsed) is type(task.ground_truth) and parsed == task.ground_truth:
                r_correct = 1.0
        elif parsed is not None:
            if type(parsed) is type(task.ground_truth) and parsed == task.ground_truth:
                r_correct = 1.0

    elif task.skill == "tool_json":
        req_keys = {"user", "day", "room", "prio"}
        parsed_obj = None
        if ans_str is not None:
            try:
                parsed_obj = json.loads(ans_str)
            except Exception:
                parsed_obj = None
        else:
            # Try finding raw JSON object in malformed output for additive diagnostic
            m_js = re.search(r"\{[^{}]+\}", completion)
            if m_js is not None:
                try:
                    parsed_obj = json.loads(m_js.group(0))
                except Exception:
                    parsed_obj = None

        if tag_ok and isinstance(parsed_obj, dict) and set(parsed_obj.keys()) == req_keys:
            r_format = 1.0
        if isinstance(parsed_obj, dict) and parsed_obj == task.ground_truth:
            # Verify exact types (int for room, str for user/day/prio)
            if (
                isinstance(parsed_obj.get("room"), int)
                and not isinstance(parsed_obj.get("room"), bool)
                and parsed_obj == task.ground_truth
            ):
                r_correct = 1.0
    else:
        raise ValueError(f"Unknown skill: {task.skill}")

    r_mult = float(r_format * r_correct)
    r_add = round(0.3 * r_format + 0.7 * r_correct, 6)
    return {
        "r_format": r_format,
        "r_correct": r_correct,
        "r_mult": r_mult,
        "r_add": r_add,
    }


def audit_verifier_invariants(test_tasks: list[RLTask]) -> dict[str, Any]:
    """Verify Oracle=1.0, NOP=0.0, and 0.0 false-positive rate on malformed adversarial outputs."""
    oracle_concise_hits = 0
    oracle_verbose_hits = 0
    nop_hits = 0
    malformed_fp = 0
    malformed_total = 0

    malformed_templates = [
        "",
        "   ",
        "<think></think><ans></ans>",
        "<think> 1+1=2 </think><ans>not_valid</ans>",
        "<ans>42</ans>",
        '{"user":"wrong","day":"Monday","room":1,"prio":"low"}',
        "<think> guessing </think><ans>{bad json}</ans>",
        "<think> x </think><ans>{\"user\":\"x\",\"day\":\"Monday\"}</ans>",
    ]

    for t in test_tasks:
        oc = verify_completion(t, t.concise_completion)
        ov = verify_completion(t, t.verbose_completion)
        if oc["r_mult"] == 1.0:
            oracle_concise_hits += 1
        if ov["r_mult"] == 1.0:
            oracle_verbose_hits += 1
        if verify_completion(t, "")["r_mult"] != 0.0:
            nop_hits += 1
        # Also test right-answer-without-tags (MUST have r_mult == 0.0!)
        raw_ans = json.dumps(t.ground_truth, separators=(",", ":")) if isinstance(t.ground_truth, dict) else _fmt_val(t.ground_truth)
        for bad in malformed_templates + [raw_ans, f"<ans>{raw_ans}</ans>", f"<think></think><ans>{raw_ans}</ans>"]:
            malformed_total += 1
            if verify_completion(t, bad)["r_mult"] != 0.0:
                malformed_fp += 1

    n = len(test_tasks)
    ok = (
        oracle_concise_hits == n
        and oracle_verbose_hits == n
        and nop_hits == 0
        and malformed_fp == 0
    )
    return {
        "n_test_tasks": n,
        "oracle_concise_pass_rate": round(oracle_concise_hits / max(1, n), 6),
        "oracle_verbose_pass_rate": round(oracle_verbose_hits / max(1, n), 6),
        "nop_pass_rate": round(nop_hits / max(1, n), 6),
        "malformed_checked": malformed_total,
        "malformed_false_positives": malformed_fp,
        "malformed_fp_rate": round(malformed_fp / max(1, malformed_total), 6),
        "pass": ok,
    }
