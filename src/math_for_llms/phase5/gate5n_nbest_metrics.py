"""Phase 5 — Gate 5N Exact PT-BR ASR Evaluation Metrics & 10,000-Resample Paired Cluster Bootstrap.

Exact pure-Python/NumPy parity with `bemtevi/v2/text_norm.py` and `bemtevi/v2/metrics_v2.py`
(zero external `jiwer` dependency; exact Wagner-Fischer Levenshtein alignment):
  1. Standard Whisper-norm WER & CER (`normalize_ptbr_eval`)
  2. Keep-Parens Spoken WER & CER (`normalize_ptbr_keep_parens`: replaces `(` / `)` with spaces
     before `normalize_ptbr_eval`, measuring true spoken accuracy without the FLEURS `+2.01 pp`
     parenthetical normalizer artifact)
  3. True-Case Punctuated WER & CER (`normalize_ptbr_truecase`)
  4. Word-aligned Punctuation F1 `{., ?, !, ,}` and Case Accuracy
  5. Targeted Proper-Noun WER (mid-sentence capitalized words in `ref_tc`), Diacritic-Word WER,
     and OOV / Uncommon-Word WER (words outside a reference common PT-BR vocabulary)
  6. 10,000-resample paired cluster bootstrap (`paired_cluster_bootstrap_v2`, clustered by
     `ref_norm`, `seed=2026`) plus pooled 4-split macro-mean paired cluster bootstrap!
"""

from __future__ import annotations

import difflib
import html
import re
import unicodedata
from typing import Any

import numpy as np

PTBR_LOWER = "abcdefghijklmnopqrstuvwxyzáàâãéêíóôõúç"
PTBR_UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZÁÀÂÃÉÊÍÓÔÕÚÇ"
PTBR_DIGITS = "0123456789"
PTBR_PUNCT = ".,?!:;-%"
PTBR_ALLOWED_CHARS = frozenset(PTBR_LOWER + PTBR_UPPER + PTBR_DIGITS + PTBR_PUNCT + " ")
DIACRITIC_CHARS = frozenset("áàâãéêíóôõúçÁÀÂÃÉÊÍÓÔÕÚÇ")
PUNCT_MARKS = (".", ",", "?", "!")

_RARE_DIACRITIC_MAP = str.maketrans({
    "ä": "a", "Ä": "A", "å": "a", "Å": "A", "ā": "a", "Ā": "A",
    "ë": "e", "Ë": "E", "è": "e", "È": "E", "ē": "e", "Ē": "E",
    "ï": "i", "Ï": "I", "ì": "i", "Ì": "I", "î": "i", "Î": "I", "ī": "i", "Ī": "I",
    "ö": "o", "Ö": "O", "ò": "o", "Ò": "O", "ø": "o", "Ø": "O", "ō": "o", "Ō": "O",
    "ü": "u", "Ü": "U", "ù": "u", "Ù": "U", "û": "u", "Û": "U", "ū": "u", "Ū": "U",
    "ñ": "n", "Ñ": "N", "ý": "y", "Ý": "Y", "ÿ": "y", "Ÿ": "Y",
    "š": "s", "Š": "S", "ž": "z", "Ž": "Z", "č": "c", "Č": "C",
    "ß": "ss", "æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE",
})

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_BRACKET_TAG_RE = re.compile(r"[<\[][^>\]]*[>\]]")
_PAREN_TAG_RE = re.compile(r"\(([^)]+?)\)")
_DASHES_RE = re.compile(r"[\u2010\u2011\u2012\u2013\u2014\u2015\u2212]")
_QUOTES_RE = re.compile(r"[\"\u201c\u201d\u201e\u201f\u00ab\u00bb\u2018\u2019\u201a\u201b`´']")
_ELLIPSIS_RE = re.compile(r"\.{2,}|\u2026")
_MULTI_PUNCT_RE = re.compile(r"([.,?!:;%])\1+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,?!:;%])")
_PUNCT_NO_SPACE_AFTER_RE = re.compile(r"([,?!:;])([^\s0-9.,?!:;%])")
_DASH_SPACING_RE = re.compile(r"-{2,}")
_WS_RE = re.compile(r"\s+")
_TRAIL_PUNCT_RE = re.compile(r"([.,?!]+)$")
_STRIP_PUNCT_RE = re.compile(r"[.,?!:;%\-]+")


def normalize_ptbr_eval(text: str) -> str:
    """Exact lowercase, punctuation-stripped, diacritic-preserving PT-BR eval normalizer."""
    s = unicodedata.normalize("NFKC", text or "").lower()
    s = _BRACKET_TAG_RE.sub("", s)
    s = _PAREN_TAG_RE.sub("", s)
    out: list[str] = []
    for ch in s:
        cat = unicodedata.category(ch)
        if cat[0] in ("M", "S", "P"):
            out.append(" ")
        else:
            out.append(ch)
    return " ".join("".join(out).split())


def normalize_ptbr_keep_parens(text: str) -> str:
    """Keep-Parens Spoken PT-BR eval normalizer: preserves spoken clauses inside `(...)`."""
    s = (text or "").replace("(", " ").replace(")", " ")
    return normalize_ptbr_eval(s)


def normalize_ptbr_truecase(text: str) -> str:
    """Exact clean PT-BR true-case + digits + standard punctuation normalizer."""
    if not text:
        return ""
    s = html.unescape(text)
    s = _HTML_TAG_RE.sub(" ", s)
    s = unicodedata.normalize("NFKC", s)
    s = "".join(" " if unicodedata.category(c)[0] == "C" else c for c in s)
    s = _DASHES_RE.sub("-", s)
    s = _ELLIPSIS_RE.sub(".", s)
    s = _QUOTES_RE.sub(" ", s)
    s = s.translate(_RARE_DIACRITIC_MAP)
    s = "".join(ch if ch in PTBR_ALLOWED_CHARS else " " for ch in s)
    s = _DASH_SPACING_RE.sub("-", s)
    s = _MULTI_PUNCT_RE.sub(r"\1", s)
    s = _WS_RE.sub(" ", s).strip()
    s = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", s)
    s = _PUNCT_NO_SPACE_AFTER_RE.sub(r"\1 \2", s)
    s = re.sub(r"^[\s.,?!:;%-]+", "", s)
    s = re.sub(r"[\s-]+$", "", s)
    s = _WS_RE.sub(" ", s).strip()

    alpha_chars = [c for c in s if c.isalpha()]
    if len(alpha_chars) >= 10 and (sum(c.isupper() for c in alpha_chars) / len(alpha_chars)) >= 0.85:
        out_chars = list(s.lower())
        cap_next = True
        for i, ch in enumerate(out_chars):
            if cap_next and ch.isalpha():
                out_chars[i] = ch.upper()
                cap_next = False
            elif ch in ".?!":
                cap_next = True
        s = "".join(out_chars)
    return s


def levenshtein_distance(a: list[str] | str, b: list[str] | str) -> int:
    """Exact minimum edit distance (substitutions + deletions + insertions), matching `jiwer`."""
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    if n < m:
        a, b = b, a
        n, m = m, n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        ai = a[i - 1]
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if ai == b[j - 1] else 1
            d_del = prev[j] + 1
            d_ins = cur[j - 1] + 1
            d_sub = prev[j - 1] + cost
            cur[j] = d_del if (d_del <= d_ins and d_del <= d_sub) else (d_ins if d_ins <= d_sub else d_sub)
        prev = cur
    return prev[m]


def levenshtein_ref_word_hits(ref: list[str], hyp: list[str]) -> list[bool]:
    """Return boolean list of length `len(ref)` indicating whether each reference word is an exact hit
    under minimum-edit-distance alignment (for exact Proper-Noun / Diacritic / OOV recall/WER)."""
    n, m = len(ref), len(hyp)
    if n == 0:
        return []
    if m == 0:
        return [False] * n
    # Full DP table (small: typical utterance <= 60 words)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        dpi = dp[i]
        dpp = dp[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            v = dpp[j - 1] + cost
            v_del = dpp[j] + 1
            v_ins = dpi[j - 1] + 1
            if v_del < v:
                v = v_del
            if v_ins < v:
                v = v_ins
            dpi[j] = v
    hits = [False] * n
    i, j = n, m
    while i > 0 and j > 0:
        if ref[i - 1] == hyp[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            hits[i - 1] = True
            i -= 1
            j -= 1
        elif dp[i][j] == dp[i - 1][j - 1] + 1:
            i -= 1
            j -= 1
        elif dp[i][j] == dp[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return hits


def _extract_word_punct_case(text_tc: str) -> list[tuple[str, str, str]]:
    """Split true-case text into `(lower_word, raw_word_no_punct, trailing_punct_in_set)`."""
    out: list[tuple[str, str, str]] = []
    for tok in text_tc.split():
        m = _TRAIL_PUNCT_RE.search(tok)
        p = ""
        if m:
            for ch in m.group(1):
                if ch in PUNCT_MARKS:
                    p = ch
                    break
        w_raw = _STRIP_PUNCT_RE.sub("", tok)
        w_low = w_raw.lower()
        if w_low:
            out.append((w_low, w_raw, p))
        elif p and out:
            lw, rw, prev_p = out[-1]
            if not prev_p:
                out[-1] = (lw, rw, p)
    return out


def compute_v2_utterance_stats(
    refs_raw: list[str],
    hyps_raw: list[str],
    common_vocab: set[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute Standard Whisper-norm WER/CER, Keep-Parens Spoken WER/CER, True-Case WER/CER,
    Punctuation F1, Case Accuracy, Proper-Noun error rate, Diacritic-word error rate, and OOV/Uncommon error rate."""
    n = len(refs_raw)
    assert len(hyps_raw) == n

    utt_stats: list[dict[str, Any]] = []
    tot_we, tot_w = 0, 0
    tot_ce, tot_c = 0, 0
    tot_kp_we, tot_kp_w = 0, 0
    tot_kp_ce, tot_kp_c = 0, 0
    tot_tc_we, tot_tc_w = 0, 0
    tot_tc_ce, tot_tc_c = 0, 0

    tot_prop_err, tot_prop_w = 0, 0
    tot_diac_err, tot_diac_w = 0, 0
    tot_oov_err, tot_oov_w = 0, 0

    p_tp = {m: 0 for m in PUNCT_MARKS}
    p_fp = {m: 0 for m in PUNCT_MARKS}
    p_fn = {m: 0 for m in PUNCT_MARKS}
    case_hits = 0
    case_total = 0

    for i in range(n):
        ref_eval = normalize_ptbr_eval(refs_raw[i])
        hyp_eval = normalize_ptbr_eval(hyps_raw[i])
        ref_kp = normalize_ptbr_keep_parens(refs_raw[i])
        hyp_kp = normalize_ptbr_keep_parens(hyps_raw[i])
        ref_tc = normalize_ptbr_truecase(refs_raw[i])
        hyp_tc = normalize_ptbr_truecase(hyps_raw[i])

        # Standard Whisper-norm WER / CER
        rw_eval = ref_eval.split()
        hw_eval = hyp_eval.split()
        we = levenshtein_distance(rw_eval, hw_eval)
        nw = len(rw_eval)
        ce = levenshtein_distance(ref_eval, hyp_eval)
        nc = len(ref_eval)

        # Keep-Parens Spoken WER / CER
        rw_kp = ref_kp.split()
        hw_kp = hyp_kp.split()
        kp_we = levenshtein_distance(rw_kp, hw_kp)
        kp_nw = len(rw_kp)
        kp_ce = levenshtein_distance(ref_kp, hyp_kp)
        kp_nc = len(ref_kp)

        # True-case punctuated WER / CER
        rw_tc = ref_tc.split()
        hw_tc = hyp_tc.split()
        twe = levenshtein_distance(rw_tc, hw_tc)
        tnw = len(rw_tc)
        tce = levenshtein_distance(ref_tc, hyp_tc)
        tnc = len(ref_tc)

        # Targeted Proper-Noun, Diacritic, and OOV/Uncommon word error rates (aligned on Keep-Parens spoken words!)
        # Identify mid-sentence capitalized proper nouns from ref_tc (excluding sentence-initial words after . ? !)
        ref_tc_toks = _extract_word_punct_case(ref_tc)
        proper_words_in_utt: set[str] = set()
        after_sent_end = True
        for lw, rw, rp in ref_tc_toks:
            if not after_sent_end and len(rw) >= 2 and rw[0].isupper() and any(c.isalpha() for c in rw):
                proper_words_in_utt.add(lw)
            after_sent_end = rp in (".", "?", "!")

        ref_hits_kp = levenshtein_ref_word_hits(rw_kp, hw_kp)
        prop_w_i, prop_e_i = 0, 0
        diac_w_i, diac_e_i = 0, 0
        oov_w_i, oov_e_i = 0, 0
        for w, is_hit in zip(rw_kp, ref_hits_kp):
            if w in proper_words_in_utt:
                prop_w_i += 1
                if not is_hit:
                    prop_e_i += 1
            if any(ch in DIACRITIC_CHARS for ch in w):
                diac_w_i += 1
                if not is_hit:
                    diac_e_i += 1
            if common_vocab is not None and w not in common_vocab and any(ch.isalpha() for ch in w):
                oov_w_i += 1
                if not is_hit:
                    oov_e_i += 1

        # Word-aligned Punctuation F1 & Case Accuracy (exact match to bemtevi/v2/metrics_v2.py)
        r_toks = ref_tc_toks
        h_toks = _extract_word_punct_case(hyp_tc)
        r_low = [x[0] for x in r_toks]
        h_low = [x[0] for x in h_toks]
        sm = difflib.SequenceMatcher(a=r_low, b=h_low, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for ri, hi in zip(range(i1, i2), range(j1, j2)):
                    _, rw_s, rp = r_toks[ri]
                    _, hw_s, hp = h_toks[hi]
                    if any(ch.isalpha() for ch in rw_s):
                        case_total += 1
                        if rw_s == hw_s:
                            case_hits += 1
                    if rp == hp:
                        if rp in p_tp:
                            p_tp[rp] += 1
                    else:
                        if rp in p_fn:
                            p_fn[rp] += 1
                        if hp in p_fp:
                            p_fp[hp] += 1
            elif tag == "delete":
                for ri in range(i1, i2):
                    rp = r_toks[ri][2]
                    if rp in p_fn:
                        p_fn[rp] += 1
            elif tag == "insert":
                for hi in range(j1, j2):
                    hp = h_toks[hi][2]
                    if hp in p_fp:
                        p_fp[hp] += 1
            elif tag == "replace":
                for ri in range(i1, i2):
                    rp = r_toks[ri][2]
                    if rp in p_fn:
                        p_fn[rp] += 1
                for hi in range(j1, j2):
                    hp = h_toks[hi][2]
                    if hp in p_fp:
                        p_fp[hp] += 1

        tot_we += we
        tot_w += nw
        tot_ce += ce
        tot_c += nc
        tot_kp_we += kp_we
        tot_kp_w += kp_nw
        tot_kp_ce += kp_ce
        tot_kp_c += kp_nc
        tot_tc_we += twe
        tot_tc_w += tnw
        tot_tc_ce += tce
        tot_tc_c += tnc
        tot_prop_err += prop_e_i
        tot_prop_w += prop_w_i
        tot_diac_err += diac_e_i
        tot_diac_w += diac_w_i
        tot_oov_err += oov_e_i
        tot_oov_w += oov_w_i

        utt_stats.append({
            "idx": i,
            "ref_norm": ref_eval,
            "hyp_norm": hyp_eval,
            "ref_kp": ref_kp,
            "hyp_kp": hyp_kp,
            "ref_tc": ref_tc,
            "hyp_tc": hyp_tc,
            "w_edits": we,
            "words": nw,
            "c_edits": ce,
            "chars": nc,
            "kp_w_edits": kp_we,
            "kp_words": kp_nw,
            "kp_c_edits": kp_ce,
            "kp_chars": kp_nc,
            "tc_w_edits": twe,
            "tc_words": tnw,
            "tc_c_edits": tce,
            "tc_chars": tnc,
            "prop_edits": prop_e_i,
            "prop_words": prop_w_i,
            "diac_edits": diac_e_i,
            "diac_words": diac_w_i,
            "oov_edits": oov_e_i,
            "oov_words": oov_w_i,
        })

    tp_all = sum(p_tp.values())
    fp_all = sum(p_fp.values())
    fn_all = sum(p_fn.values())
    prec_all = tp_all / max(1, tp_all + fp_all)
    rec_all = tp_all / max(1, tp_all + fn_all)
    f1_all = (2.0 * prec_all * rec_all / max(1e-12, prec_all + rec_all)) if (tp_all > 0) else 0.0

    per_mark_f1 = {}
    for m in PUNCT_MARKS:
        tp, fp, fn = p_tp[m], p_fp[m], p_fn[m]
        pr = tp / max(1, tp + fp)
        rc = tp / max(1, tp + fn)
        f1 = (2.0 * pr * rc / max(1e-12, pr + rc)) if (tp > 0) else 0.0
        per_mark_f1[m] = {"tp": tp, "fp": fp, "fn": fn, "f1_pct": round(100.0 * f1, 2)}

    summary = {
        "n_clips": n,
        "n_unique_refs": len({u["ref_norm"] for u in utt_stats}),
        "norm_wer_pct": round(100.0 * tot_we / max(1, tot_w), 2),
        "norm_cer_pct": round(100.0 * tot_ce / max(1, tot_c), 2),
        "kp_wer_pct": round(100.0 * tot_kp_we / max(1, tot_kp_w), 2),
        "kp_cer_pct": round(100.0 * tot_kp_ce / max(1, tot_kp_c), 2),
        "tc_wer_pct": round(100.0 * tot_tc_we / max(1, tot_tc_w), 2),
        "tc_cer_pct": round(100.0 * tot_tc_ce / max(1, tot_tc_c), 2),
        "punct_f1_pct": round(100.0 * f1_all, 2),
        "punct_prec_pct": round(100.0 * prec_all, 2),
        "punct_rec_pct": round(100.0 * rec_all, 2),
        "punct_per_mark": per_mark_f1,
        "case_acc_pct": round(100.0 * case_hits / max(1, case_total), 2),
        "case_matched_words": case_total,
        "proper_noun_err_pct": round(100.0 * tot_prop_err / max(1, tot_prop_w), 2),
        "proper_noun_words": tot_prop_w,
        "proper_noun_errors": tot_prop_err,
        "diacritic_err_pct": round(100.0 * tot_diac_err / max(1, tot_diac_w), 2),
        "diacritic_words": tot_diac_w,
        "oov_err_pct": round(100.0 * tot_oov_err / max(1, tot_oov_w), 2) if common_vocab is not None else None,
        "oov_words": tot_oov_w if common_vocab is not None else None,
        "oov_errors": tot_oov_err if common_vocab is not None else None,
    }
    return summary, utt_stats


def paired_cluster_bootstrap_v2(
    utts_a: list[dict[str, Any]],
    utts_b: list[dict[str, Any]],
    metric: str = "wer",
    n_boot: int = 10000,
    seed: int = 2026,
) -> dict[str, Any]:
    """10,000-resample paired cluster bootstrap for `metric(B) - metric(A)` (negative = B improves over A)."""
    assert len(utts_a) == len(utts_b)
    clusters: dict[str, list[int]] = {}
    for i, u in enumerate(utts_a):
        assert u["ref_norm"] == utts_b[i]["ref_norm"], f"Misaligned ref at idx {i}"
        clusters.setdefault(u["ref_norm"], []).append(i)

    key_map = {
        "wer": ("w_edits", "words", 100.0),
        "cer": ("c_edits", "chars", 100.0),
        "kp_wer": ("kp_w_edits", "kp_words", 100.0),
        "kp_cer": ("kp_c_edits", "kp_chars", 100.0),
        "tc_wer": ("tc_w_edits", "tc_words", 100.0),
        "tc_cer": ("tc_c_edits", "tc_chars", 100.0),
        "proper_noun_err": ("prop_edits", "prop_words", 100.0),
        "diacritic_err": ("diac_edits", "diac_words", 100.0),
        "oov_err": ("oov_edits", "oov_words", 100.0),
    }
    assert metric in key_map, f"Unsupported metric: {metric}"
    num_k, den_k, scale = key_map[metric]

    c_na, c_nb, c_d = [], [], []
    for idxs in clusters.values():
        c_na.append(sum(utts_a[i][num_k] for i in idxs))
        c_nb.append(sum(utts_b[i][num_k] for i in idxs))
        c_d.append(sum(utts_a[i][den_k] for i in idxs))

    na = np.array(c_na, dtype=np.float64)
    nb = np.array(c_nb, dtype=np.float64)
    d = np.array(c_d, dtype=np.float64)
    n_c = len(d)

    val_a = scale * na.sum() / max(1.0, d.sum())
    val_b = scale * nb.sum() / max(1.0, d.sum())
    obs_diff = val_b - val_a

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    sum_d = np.maximum(1.0, d[idx].sum(axis=1))
    boot_diffs = scale * (nb[idx].sum(axis=1) - na[idx].sum(axis=1)) / sum_d

    ci_lo, ci_hi = np.percentile(boot_diffs, [2.5, 97.5])
    p_pos = float(np.mean(boot_diffs >= 0.0))
    p_neg = float(np.mean(boot_diffs <= 0.0))
    p_two = min(1.0, 2.0 * min(p_pos, p_neg))

    return {
        "metric": metric,
        "n_clusters": n_c,
        "val_a": round(float(val_a), 3),
        "val_b": round(float(val_b), 3),
        "diff_b_minus_a": round(float(obs_diff), 3),
        "ci95_lo": round(float(ci_lo), 3),
        "ci95_hi": round(float(ci_hi), 3),
        "p_value_two_sided": round(float(p_two), 4),
        "significant_at_0.05": bool(ci_lo > 0.0 or ci_hi < 0.0),
    }


def paired_four_split_macro_bootstrap(
    split_utts_a: dict[str, list[dict[str, Any]]],
    split_utts_b: dict[str, list[dict[str, Any]]],
    splits: tuple[str, ...] = ("fleurs_test_clean", "fleurs_test_spk", "cv_test_clean", "cv_test_spk"),
    metric: str = "wer",
    n_boot: int = 10000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Stratified 10,000-resample paired cluster bootstrap for the 4-split macro mean `metric(B) - metric(A)`."""
    key_map = {
        "wer": ("w_edits", "words", 100.0),
        "kp_wer": ("kp_w_edits", "kp_words", 100.0),
        "tc_wer": ("tc_w_edits", "tc_words", 100.0),
        "proper_noun_err": ("prop_edits", "prop_words", 100.0),
        "oov_err": ("oov_edits", "oov_words", 100.0),
    }
    num_k, den_k, scale = key_map[metric]
    rng = np.random.default_rng(seed)

    boot_sum = np.zeros(n_boot, dtype=np.float64)
    val_a_list, val_b_list = [], []
    for sp in splits:
        ua, ub = split_utts_a[sp], split_utts_b[sp]
        clusters: dict[str, list[int]] = {}
        for i, u in enumerate(ua):
            assert u["ref_norm"] == ub[i]["ref_norm"]
            clusters.setdefault(u["ref_norm"], []).append(i)
        na = np.array([sum(ua[i][num_k] for i in idxs) for idxs in clusters.values()], dtype=np.float64)
        nb = np.array([sum(ub[i][num_k] for i in idxs) for idxs in clusters.values()], dtype=np.float64)
        d = np.array([sum(ua[i][den_k] for i in idxs) for idxs in clusters.values()], dtype=np.float64)
        val_a_list.append(scale * na.sum() / max(1.0, d.sum()))
        val_b_list.append(scale * nb.sum() / max(1.0, d.sum()))
        idx = rng.integers(0, len(d), size=(n_boot, len(d)))
        boot_sum += scale * (nb[idx].sum(axis=1) - na[idx].sum(axis=1)) / np.maximum(1.0, d[idx].sum(axis=1))

    boot_diffs = boot_sum / len(splits)
    val_a = float(np.mean(val_a_list))
    val_b = float(np.mean(val_b_list))
    ci_lo, ci_hi = np.percentile(boot_diffs, [2.5, 97.5])
    p_pos = float(np.mean(boot_diffs >= 0.0))
    p_neg = float(np.mean(boot_diffs <= 0.0))
    p_two = min(1.0, 2.0 * min(p_pos, p_neg))

    return {
        "metric": f"4split_macro_{metric}",
        "val_a": round(val_a, 3),
        "val_b": round(val_b, 3),
        "diff_b_minus_a": round(val_b - val_a, 3),
        "ci95_lo": round(float(ci_lo), 3),
        "ci95_hi": round(float(ci_hi), 3),
        "p_value_two_sided": round(float(p_two), 4),
        "significant_at_0.05": bool(ci_lo > 0.0 or ci_hi < 0.0),
    }
