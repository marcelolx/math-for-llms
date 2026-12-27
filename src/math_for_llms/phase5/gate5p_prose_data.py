"""Phase 5 — Gate 5P Track 5P.1: Open-Domain Multi-Passage Prose Episodic Memory Benchmark.

Strictly naturalistic English biography & technical-fact prose tokenized with standard WikiText-103
BPE (`data/wikitext103_8k/tokenizer.json`, `vocab=8192`):
  - ZERO synthetic schema tokens (`NO REL_CODE`, `NO Q_CODE`, `NO special relation IDs`)!
  - Multi-token answers (`2–5` BPE tokens for gist facts + `.`; `6` BPE tokens for alphanumeric
    verbatim serial codes like `K7-492`).
  - Real WikiText-103 distractor prose interleaved in every evicted chunk (sampled from `train.bin`
    for train episodes and strictly disjoint `val.bin` for eval episodes!).
  - Strict zero-overlap train/eval split on BOTH:
      1. Entity names (completely disjoint first-name & last-name pools -> 0 shared names!).
      2. Query phrasing templates (strictly held-out paraphrase templates in eval!).
  - Supports:
      * `ID` (`4` evicted chunks × 128 tok = 512 evicted tok) & `2x OOD` (`8` chunks = 1,024 tok)
      * Cross-chunk fact overwrites with varied natural update phrasings (tracking both overwrite
        EM/F1 and stale-fact error rate!)
      * Evicted gist-paraphrase queries, evicted verbatim serial queries, AND local in-window
        queries (where the answer appears naturally inside the current window, testing pure `h_t`
        read-gate skip & local recall!)
      * Exact key-deranged controls (swapping the queried entity to a different evicted entity
        while preserving the exact held-out question template!).
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
WT103_DIR = ROOT / "data" / "wikitext103_8k"

# Strictly disjoint First & Last names (ZERO overlap between TRAIN and EVAL!)
TRAIN_FIRST_NAMES = [
    "Elena", "Marcus", "Clara", "Victor", "Nadia", "Arthur", "Hannah", "Lucas",
    "Sofia", "Daniel", "Rachel", "Owen", "Miriam", "Simon", "Tessa", "Julian",
    "Naomi", "Felix", "Laura", "Henry", "Iris", "Gabriel", "Maya", "Caleb",
    "Lydia", "Nathan", "Audrey", "Roman", "Freya", "Jonas", "Diana", "Miles",
    "Sylvia", "Oscar", "Keira", "Grant",
]
TRAIN_LAST_NAMES = [
    "Vance", "Mercer", "Thorne", "Keller", "Sato", "Almeida", "Brooks", "Novak",
    "Lin", "Ferreira", "Vargas", "Hayes", "Patel", "Richter", "Moreira", "Walsh",
    "Chen", "Gomez", "Foster", "Bennett", "Costa", "Snyder", "Mendes", "Price",
    "Rossi", "Diaz", "Grant", "Nunes", "Palmer", "Burke", "Silva", "Reed",
    "Kowalski", "Park", "Weber", "Stone",
]

EVAL_FIRST_NAMES = [
    "Beatriz", "Adrian", "Camila", "Martin", "Helena", "Rafael", "Valeria", "Tobias",
    "Estela", "Gideon", "Paloma", "Cedric", "Sabrina", "Dorian", "Alicia", "Hector",
    "Marina", "Roland", "Renata", "Conrad",
]
EVAL_LAST_NAMES = [
    "Nogueira", "Caldwell", "Bauer", "Santana", "Holloway", "Teixeira", "Larson", "Pacheco",
    "Whitman", "Cardoso", "Kramer", "Figueira", "Dalton", "Ribeiro", "Vogel", "Macedo",
    "Sterling", "Fonseca", "Kerr", "Duarte",
]

# Multi-token natural answers (every item verified to be 2..5 WT103 BPE tokens!)
CITIES = [
    "Porto Alegre", "Curitiba", "Montevideo", "Belo Horizonte", "Recife",
    "San Diego", "Salt Lake City", "New Orleans", "Baton Rouge", "Santa Barbara",
    "Grand Rapids", "Fort Worth", "Des Moines", "Little Rock", "Palm Springs",
    "Cedar Rapids", "Green Bay", "Ann Arbor", "Palo Alto", "Cape Town",
    "Hong Kong", "Kuala Lumpur", "Buenos Aires", "Mexico City", "Rio de Janeiro",
    "Sao Paulo", "Santa Fe", "Key West", "Long Beach", "Newport News",
    "Rapid City", "Sioux Falls", "Las Vegas", "San Antonio", "San Jose",
    "El Paso", "Kansas City", "Jersey City", "New Haven", "White Plains",
    "West Point", "Oak Ridge", "Los Alamos", "Coral Gables", "Boca Raton",
    "Daytona Beach", "Myrtle Beach", "Virginia Beach",
]

DIVISIONS = [
    "photonics division", "cryogenic optics", "marine acoustics", "orbital telemetry",
    "quantum sensors", "thermal robotics", "plasma physics", "seismic imaging",
    "coastal hydrology", "battery chemistry", "silicon lithography", "turbine aerodynamics",
    "polymer synthesis", "radar navigation", "acoustic sonar", "fusion magnetics",
    "solar metallurgy", "optical computing", "microbial genetics", "ceramic composites",
    "satellite geodesy", "carbon capture", "hydraulic systems", "laser interferometry",
    "neural compilers", "arctic glaciology", "tidal engineering", "spectral astronomy",
    "biomedical imaging", "materials metrology",
]

AFFILIATIONS = [
    "Pacific Institute", "Northern Observatory", "Cascade Dynamics", "Meridian Systems",
    "Horizon Laboratories", "Summit Foundation", "Atlas Research", "Vanguard Center",
    "Frontier Consortium", "Beacon Scientific", "Pinnacle Robotics", "Harbor Technologies",
    "Alpine Geophysics", "Canyon Aerospace", "Delta Bioengineering", "Emerald Photonics",
    "Granite Energy", "Harbor Medical", "Ivory Computing", "Keystone Materials",
    "Lagoon Oceanography", "Monarch Instruments", "Nautilus Marine", "Orchard Genomics",
    "Prairie Climatology", "Redwood Electronics", "Sequoia Acoustics", "Timberline Optics",
    "Valley Semiconductor", "Zephyr Propulsion",
]

# Naturalistic fact-statement templates (varied surface prose; answer ALWAYS right before period!)
FACT_TEMPLATES = {
    "location": {
        "train_init": [
            "Dr. {ent} established the regional robotics laboratory in {val}.",
            "In {yr}, {ent} opened a new field research office in {val}.",
            "According to the annual roster, {ent} runs daily operations in {val}.",
            "After the spring symposium, {ent} relocated the main studio to {val}.",
            "Records from {yr} place the engineering headquarters of {ent} in {val}.",
        ],
        "eval_init": [
            "Following the fellowship grant, {ent} settled the testing station in {val}.",
            "Since {yr}, the primary research branch led by {ent} has operated in {val}.",
            "The technical directory lists the active hub of {ent} in {val}.",
        ],
        "train_overwrite": [
            "Following the board reorganization in {yr}, {ent} moved headquarters to {val}.",
            "Later that season, {ent} transferred all laboratory operations to {val}.",
            "An updated staffing memo confirms that {ent} relocated permanently to {val}.",
        ],
        "eval_overwrite": [
            "Under the revised {yr} charter, {ent} shifted the entire division to {val}.",
            "In a subsequent restructuring, {ent} moved the working base to {val}.",
        ],
    },
    "division": {
        "train_init": [
            "At the center, {ent} currently directs the research group for {val}.",
            "Since {yr}, {ent} has chaired the specialist unit in {val}.",
            "Colleagues credit {ent} with leading the technical program on {val}.",
            "During the audit, {ent} presented the roadmap for {val}.",
            "Internal briefings assign {ent} to oversee projects in {val}.",
        ],
        "eval_init": [
            "Within the faculty, {ent} heads the experimental team studying {val}.",
            "The {yr} appointment placed {ent} in charge of {val}.",
            "Published notes indicate that {ent} supervises the section on {val}.",
        ],
        "train_overwrite": [
            "After the {yr} reshuffle, {ent} switched focus to lead {val}.",
            "Following a leadership change, {ent} took over the portfolio of {val}.",
            "The latest committee charter reassigns {ent} to direct {val}.",
        ],
        "eval_overwrite": [
            "As part of the {yr} transition, {ent} moved into heading {val}.",
            "A recent appointment transferred {ent} to manage {val}.",
        ],
    },
    "affiliation": {
        "train_init": [
            "For the {yr} term, {ent} accepted a senior fellowship at {val}.",
            "Biographical filings link {ent} with the research staff of {val}.",
            "In {yr}, {ent} joined the engineering board of {val}.",
            "Project proposals list {ent} as principal investigator at {val}.",
            "Public archives show that {ent} works full time with {val}.",
        ],
        "eval_init": [
            "Official credentials register {ent} as a lead scientist at {val}.",
            "Throughout {yr}, {ent} held a permanent chair with {val}.",
            "Conference proceedings identify {ent} as representing {val}.",
        ],
        "train_overwrite": [
            "After leaving the previous post in {yr}, {ent} signed on with {val}.",
            "Following the merger, {ent} moved to an executive role at {val}.",
            "Updated employment records show that {ent} now works for {val}.",
        ],
        "eval_overwrite": [
            "In a late {yr} departure, {ent} transferred affiliation to {val}.",
            "Recent filings indicate that {ent} has since joined {val}.",
        ],
    },
    "serial": {
        "train_init": [
            "The calibration unit assigned to {ent} carries serial {val}.",
            "Security issued hardware badge identifier {val} for {ent} under tag {val}.",
            "During onboarding in {yr}, {ent} registered instrument code {val}.",
            "Audit logs bind the testing console of {ent} to serial {val}.",
        ],
        "eval_init": [
            "Maintenance sheets record the bench instrument for {ent} as serial {val}.",
            "In {yr}, facility access granted {ent} the hardware identifier {val}.",
        ],
        "train_overwrite": [
            "After a hardware swap in {yr}, {ent} received replacement serial {val}.",
            "The updated asset ledger reissues {ent} with verification code {val}.",
        ],
        "eval_overwrite": [
            "Following equipment replacement in {yr}, {ent} was assigned serial {val}.",
        ],
    },
}

# Strictly disjoint TRAIN vs EVAL query templates (ZERO template overlap!)
QUERY_TEMPLATES = {
    "location": {
        "train": [
            "Where is {ent} currently based? Answer:",
            "Which city hosts the work of {ent} now? Answer:",
            "What city serves as headquarters for {ent}? Answer:",
            "Where does {ent} presently keep the laboratory? Answer:",
        ],
        "eval": [
            "In what city does {ent} presently operate? Answer:",
            "What is the latest location of {ent}? Answer:",
            "Which city is the current working base of {ent}? Answer:",
        ],
    },
    "division": {
        "train": [
            "Which technical division does {ent} lead? Answer:",
            "What research area is {ent} currently directing? Answer:",
            "Which specialist group does {ent} oversee? Answer:",
            "What field does {ent} head right now? Answer:",
        ],
        "eval": [
            "Which experimental domain is supervised by {ent}? Answer:",
            "What is the current research division managed by {ent}? Answer:",
            "Which technical section is now led by {ent}? Answer:",
        ],
    },
    "affiliation": {
        "train": [
            "Which organization employs {ent} now? Answer:",
            "What institution is {ent} affiliated with? Answer:",
            "Which group does {ent} currently work for? Answer:",
            "Where does {ent} hold a research appointment? Answer:",
        ],
        "eval": [
            "Which institute currently lists {ent} on staff? Answer:",
            "What is the latest organizational affiliation of {ent}? Answer:",
            "Which research body does {ent} represent today? Answer:",
        ],
    },
    "serial": {
        "train": [
            "What hardware serial is assigned to {ent}? Answer:",
            "Which instrument code belongs to {ent}? Answer:",
            "Report the verification code registered to {ent}. Answer:",
        ],
        "eval": [
            "What exact serial identifier was recorded for {ent}? Answer:",
            "State the latest hardware code issued to {ent}. Answer:",
        ],
    },
}

# Clean serial templates without duplicate {val} in sentence so answer appears strictly once at the end!
FACT_TEMPLATES["serial"]["train_init"] = [
    "The calibration unit assigned to {ent} carries serial {val}.",
    "Security issued {ent} the hardware badge identifier {val}.",
    "During onboarding in {yr}, {ent} registered instrument code {val}.",
    "Audit logs bind the testing console of {ent} to serial {val}.",
]

# Query type codes (for evaluation bookkeeping ONLY — NEVER fed to the model!)
QTYPE_GIST_STD = 0
QTYPE_GIST_OVW = 1
QTYPE_VERBATIM = 2
QTYPE_LOCAL = 3

CHUNK_LEN = 128
QUERY_PREFIX_LEN = 64
MAX_ANS_LEN = 6  # Multi-token answer (2..5 BPE tokens + '.' = 3..6, or 6-token serial)
VERB_SPAN_LEN = 6


def _filter_valid_values(tok: Tokenizer, items: list[str], min_len: int = 2, max_len: int = 5) -> list[str]:
    out = []
    for it in items:
        ids = tok.encode(" " + it).ids
        if min_len <= len(ids) <= max_len:
            out.append(it)
    return out


def _make_random_serial(rng: random.Random, tok: Tokenizer) -> str:
    """Generate an alphanumeric serial code (e.g. 'K7-492') that tokenizes to exact 6 standard WT103 BPE tokens."""
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    digits = "0123456789"
    for _ in range(50):
        c1 = rng.choice(letters)
        c2 = rng.choice(digits + letters)
        d1 = rng.choice(digits)
        d2 = rng.choice(digits)
        d3 = rng.choice(digits)
        code = f"{c1}{c2}-{d1}{d2}{d3}"
        if len(tok.encode(" " + code).ids) == VERB_SPAN_LEN:
            return code
    return "K7-492"


class OpenDomainProseDataset:
    """Zero-shortcut naturalistic English biography & technical-fact episodic memory generator."""

    def __init__(self, split: str = "train", wt103_dir: Path = WT103_DIR) -> None:
        assert split in ("train", "eval")
        self.split = split
        self.tok = Tokenizer.from_file(str(wt103_dir / "tokenizer.json"))
        self.vocab_size = int(self.tok.get_vocab_size())
        self.pad_id = 0  # Standard WT103 token 0 (never used in normal text; masked by loss mask)
        self.period_id = self.tok.encode(".").ids[0]

        # Real WikiText-103 distractor prose (strictly train.bin for train, val.bin for eval!)
        bin_path = wt103_dir / ("train.bin" if split == "train" else "val.bin")
        self.distractor_tokens = np.memmap(str(bin_path), dtype=np.uint16, mode="r")

        self.cities = _filter_valid_values(self.tok, CITIES, 2, 5)
        self.divisions = _filter_valid_values(self.tok, DIVISIONS, 2, 5)
        self.affiliations = _filter_valid_values(self.tok, AFFILIATIONS, 2, 5)
        assert len(self.cities) >= 32 and len(self.divisions) >= 20 and len(self.affiliations) >= 16

        if split == "train":
            self.entities = [f"{fn} {ln}" for fn in TRAIN_FIRST_NAMES for ln in TRAIN_LAST_NAMES]
            self.fact_key_init = "train_init"
            self.fact_key_ovw = "train_overwrite"
            self.query_key = "train"
        else:
            self.entities = [f"{fn} {ln}" for fn in EVAL_FIRST_NAMES for ln in EVAL_LAST_NAMES]
            self.fact_key_init = "eval_init"
            self.fact_key_ovw = "eval_overwrite"
            self.query_key = "eval"

    def split_audit_info(self) -> dict[str, Any]:
        train_ents = {f"{fn} {ln}" for fn in TRAIN_FIRST_NAMES for ln in TRAIN_LAST_NAMES}
        eval_ents = {f"{fn} {ln}" for fn in EVAL_FIRST_NAMES for ln in EVAL_LAST_NAMES}
        train_words = set(TRAIN_FIRST_NAMES) | set(TRAIN_LAST_NAMES)
        eval_words = set(EVAL_FIRST_NAMES) | set(EVAL_LAST_NAMES)
        q_train = {t for rel in QUERY_TEMPLATES.values() for t in rel["train"]}
        q_eval = {t for rel in QUERY_TEMPLATES.values() for t in rel["eval"]}
        f_train = {t for rel in FACT_TEMPLATES.values() for t in (rel["train_init"] + rel["train_overwrite"])}
        f_eval = {t for rel in FACT_TEMPLATES.values() for t in (rel["eval_init"] + rel["eval_overwrite"])}
        return {
            "vocab_size": self.vocab_size,
            "special_trigger_tokens": 0,
            "n_train_entities": len(train_ents),
            "n_eval_entities": len(eval_ents),
            "entity_overlap": len(train_ents & eval_ents),
            "entity_word_overlap": len(train_words & eval_words),
            "query_template_overlap": len(q_train & q_eval),
            "fact_template_overlap": len(f_train & f_eval),
            "n_cities": len(self.cities),
            "n_divisions": len(self.divisions),
            "n_affiliations": len(self.affiliations),
            "answer_bpe_len_range": [2, 5],
            "verbatim_code_bpe_len": VERB_SPAN_LEN,
        }

    def _sample_distractor(self, rng: random.Random, length: int) -> list[int]:
        if length <= 0:
            return []
        max_start = len(self.distractor_tokens) - length - 2
        st = rng.randint(0, max_start)
        arr = self.distractor_tokens[st : st + length].astype(np.int64).tolist()
        return [t if t != self.pad_id else 1 for t in arr]

    def _encode_fact_sentence(self, template: str, ent: str, val: str, yr: int) -> tuple[list[int], int, int]:
        """Encode a natural sentence and return `(token_ids, ans_start_pos, ans_len)` for training alignment ONLY."""
        prefix_txt, suffix_txt = template.split("{val}")
        prefix_txt = prefix_txt.format(ent=ent, yr=yr)
        # Ensure exact boundary tokenization matching full sentence
        p_ids = self.tok.encode(prefix_txt.rstrip()).ids
        v_ids = self.tok.encode(" " + val).ids
        s_ids = self.tok.encode(suffix_txt).ids
        full_ids = p_ids + v_ids + s_ids
        return full_ids, len(p_ids), len(v_ids)

    def _sample_value(self, rel: str, rng: random.Random, exclude: str | None = None) -> str:
        if rel == "serial":
            for _ in range(20):
                c = _make_random_serial(rng, self.tok)
                if c != exclude:
                    return c
            return _make_random_serial(rng, self.tok)
        pool = self.cities if rel == "location" else (self.divisions if rel == "division" else self.affiliations)
        for _ in range(30):
            v = rng.choice(pool)
            if v != exclude:
                return v
        return pool[0]

    def generate_episode(
        self,
        rng: random.Random,
        n_chunks: int = 4,
        n_queries: int = 8,
        derange_keys: bool = False,
    ) -> dict[str, Any]:
        """Generate one multi-chunk naturalistic prose episode with overwrites, verbatim codes, and local queries."""
        # Pick 2 * n_chunks distinct entities for evicted chunks + 2 fresh local-only entities
        n_evict_ents = max(4, n_chunks * 2)
        chosen_ents = rng.sample(self.entities, n_evict_ents + 2)
        evict_ents = chosen_ents[:n_evict_ents]
        local_ents = chosen_ents[n_evict_ents:]

        gist_rels = ("location", "division", "affiliation")

        # Track per-(entity, rel) ground truth: {latest_val, old_val, latest_chunk, latest_pos, ans_len}
        facts: dict[tuple[str, str], dict[str, Any]] = {}
        chunk_fact_specs: list[list[tuple[str, str, str, bool]]] = [[] for _ in range(n_chunks)]

        # Plan 2-3 facts per evicted chunk:
        #   - Each chunk gets 1-2 initial gist facts, plus periodic verbatim serials, plus cross-chunk overwrites!
        ent_idx = 0
        initial_gist_keys: list[tuple[str, str]] = []
        serial_keys: list[tuple[str, str]] = []

        for c in range(n_chunks):
            # 1) New gist fact
            e1 = evict_ents[ent_idx % len(evict_ents)]
            ent_idx += 1
            r1 = gist_rels[(c + rng.randint(0, 2)) % 3]
            v1 = self._sample_value(r1, rng)
            chunk_fact_specs[c].append((e1, r1, v1, False))
            initial_gist_keys.append((e1, r1))

            # 2) Either a second gist fact OR a cross-chunk overwrite of an earlier chunk's gist fact!
            if c >= 1 and initial_gist_keys and (c % 2 == 1 or c == n_chunks - 1):
                # Pick an earlier-chunk fact to overwrite cleanly!
                cand_keys = [k for k in initial_gist_keys if k[0] != e1]
                ov_ent, ov_rel = rng.choice(cand_keys)
                old_v = None
                for prev_c in range(c):
                    for pe, pr, pv, _ in chunk_fact_specs[prev_c]:
                        if pe == ov_ent and pr == ov_rel:
                            old_v = pv
                new_v = self._sample_value(ov_rel, rng, exclude=old_v)
                chunk_fact_specs[c].append((ov_ent, ov_rel, new_v, True))
            else:
                e2 = evict_ents[ent_idx % len(evict_ents)]
                ent_idx += 1
                r2 = gist_rels[(c + 1) % 3]
                v2 = self._sample_value(r2, rng)
                chunk_fact_specs[c].append((e2, r2, v2, False))
                initial_gist_keys.append((e2, r2))

            # 3) Every 2nd chunk (at least 2 per episode) includes a naturalistic verbatim serial fact!
            if c % 2 == 0 or (n_chunks >= 4 and c == n_chunks - 1):
                se = evict_ents[(ent_idx + c) % len(evict_ents)]
                if (se, "serial") in serial_keys:
                    # Overwrite an existing serial cleanly!
                    old_sv = None
                    for prev_c in range(c):
                        for pe, pr, pv, _ in chunk_fact_specs[prev_c]:
                            if pe == se and pr == "serial":
                                old_sv = pv
                    sv = self._sample_value("serial", rng, exclude=old_sv)
                    chunk_fact_specs[c].append((se, "serial", sv, True))
                else:
                    sv = self._sample_value("serial", rng)
                    chunk_fact_specs[c].append((se, "serial", sv, False))
                    serial_keys.append((se, "serial"))

        # Materialize chunks with real WikiText-103 distractor prose interleaved!
        chunks_tok = np.full((n_chunks, CHUNK_LEN), self.pad_id, dtype=np.int64)
        verb_start_mask = np.zeros((n_chunks, CHUNK_LEN), dtype=np.float32)

        for c in range(n_chunks):
            toks: list[int] = []
            # Lead-in WikiText distractor prose (12..24 tokens)
            toks.extend(self._sample_distractor(rng, rng.randint(12, 22)))

            for (ent, rel, val, is_ovw) in chunk_fact_specs[c]:
                yr = rng.randint(2018, 2026)
                tmpl_list = FACT_TEMPLATES[rel][self.fact_key_ovw if is_ovw else self.fact_key_init]
                tmpl = rng.choice(tmpl_list)
                s_ids, ans_off, ans_len = self._encode_fact_sentence(tmpl, ent, val, yr)
                # Ensure sentence fits cleanly in CHUNK_LEN
                if len(toks) + len(s_ids) + 4 > CHUNK_LEN:
                    continue
                base_pos = len(toks)
                toks.extend(s_ids)
                ans_start = base_pos + ans_off  # index of first answer token in chunk
                prev_info = facts.get((ent, rel))
                facts[(ent, rel)] = {
                    "val": val,
                    "old_val": prev_info["val"] if prev_info is not None else None,
                    "is_overwritten": prev_info is not None,
                    "chunk_idx": c,
                    "ans_start_pos": ans_start,
                    "ans_len": ans_len,
                    "rel": rel,
                    "ent": ent,
                }
                if rel == "serial" and 1 <= ans_start <= CHUNK_LEN - VERB_SPAN_LEN:
                    # Mark the token immediately BEFORE the verbatim code (predicting span [t+1 : t+1+6])
                    verb_start_mask[c, ans_start - 1] = 1.0

                # Short WikiText distractor prose between facts
                rem = CHUNK_LEN - len(toks)
                if rem > 16:
                    toks.extend(self._sample_distractor(rng, min(rng.randint(8, 16), rem - 4)))

            # Fill remainder of chunk with WikiText distractor prose
            if len(toks) < CHUNK_LEN:
                toks.extend(self._sample_distractor(rng, CHUNK_LEN - len(toks)))
            chunks_tok[c, :] = np.asarray(toks[:CHUNK_LEN], dtype=np.int64)

        # Build n_queries = 8 balanced queries per episode:
        #   - 2 standard evicted gist queries (non-overwritten)
        #   - 2 overwritten evicted gist queries
        #   - 2 evicted verbatim serial queries
        #   - 2 local in-window queries (answer explicitly in q_prefix -> gate=0!)
        std_gist = [v for v in facts.values() if v["rel"] != "serial" and not v["is_overwritten"]]
        ovw_gist = [v for v in facts.values() if v["rel"] != "serial" and v["is_overwritten"]]
        verb_facts = [v for v in facts.values() if v["rel"] == "serial"]

        q_plan: list[tuple[int, dict[str, Any] | None]] = []
        for _ in range(2):
            if std_gist:
                q_plan.append((QTYPE_GIST_STD, rng.choice(std_gist)))
            elif ovw_gist:
                q_plan.append((QTYPE_GIST_OVW, rng.choice(ovw_gist)))
        for _ in range(2):
            if ovw_gist:
                q_plan.append((QTYPE_GIST_OVW, rng.choice(ovw_gist)))
            elif std_gist:
                q_plan.append((QTYPE_GIST_STD, rng.choice(std_gist)))
        for _ in range(2):
            if verb_facts:
                q_plan.append((QTYPE_VERBATIM, rng.choice(verb_facts)))
        while len(q_plan) < n_queries - 2:
            q_plan.append((QTYPE_GIST_STD, rng.choice(list(facts.values()))))
        for li in range(2):
            q_plan.append((QTYPE_LOCAL, {"local_ent": local_ents[li % len(local_ents)]}))
        q_plan = q_plan[:n_queries]

        q_prefix = np.full((n_queries, QUERY_PREFIX_LEN), self.pad_id, dtype=np.int64)
        q_ans = np.full((n_queries, MAX_ANS_LEN), self.pad_id, dtype=np.int64)
        q_ans_mask = np.zeros((n_queries, MAX_ANS_LEN), dtype=np.float32)
        q_stale_ans = np.full((n_queries, MAX_ANS_LEN), self.pad_id, dtype=np.int64)
        q_stale_len = np.zeros((n_queries,), dtype=np.int64)
        q_needs_mem = np.zeros((n_queries,), dtype=np.float32)
        q_type = np.zeros((n_queries,), dtype=np.int64)
        # Training-only alignment metadata (chunk_idx, ans_start_pos, ans_len) for evicted queries
        q_align_chunk = np.full((n_queries,), -1, dtype=np.int64)
        q_align_pos = np.full((n_queries,), -1, dtype=np.int64)

        all_evict_ents = sorted({v["ent"] for v in facts.values()})

        for qi, (qt, info) in enumerate(q_plan):
            q_type[qi] = qt
            if qt == QTYPE_LOCAL:
                ent = info["local_ent"]
                rel = rng.choice(gist_rels)
                val = self._sample_value(rel, rng)
                yr = rng.randint(2018, 2026)
                fact_tmpl = rng.choice(FACT_TEMPLATES[rel][self.fact_key_init])
                fact_ids, _, _ = self._encode_fact_sentence(fact_tmpl, ent, val, yr)
                q_tmpl = rng.choice(QUERY_TEMPLATES[rel][self.query_key])
                q_ids = self.tok.encode(" " + q_tmpl.format(ent=ent)).ids
                # Natural local context: [short distractor] + [fact sentence] + [short distractor] + [question]
                budget = QUERY_PREFIX_LEN - len(fact_ids) - len(q_ids)
                d1 = self._sample_distractor(rng, max(0, budget // 2))
                d2 = self._sample_distractor(rng, max(0, budget - len(d1)))
                pref = (d1 + fact_ids + d2 + q_ids)[-QUERY_PREFIX_LEN:]
                q_prefix[qi, QUERY_PREFIX_LEN - len(pref) :] = np.asarray(pref, dtype=np.int64)

                ans_ids = (self.tok.encode(" " + val).ids + [self.period_id])[:MAX_ANS_LEN]
                q_ans[qi, : len(ans_ids)] = np.asarray(ans_ids, dtype=np.int64)
                q_ans_mask[qi, : len(ans_ids)] = 1.0
                q_needs_mem[qi] = 0.0
            else:
                assert info is not None
                ent = info["ent"]
                rel = info["rel"]
                val = info["val"]
                q_ent = ent
                if derange_keys and len(all_evict_ents) >= 2:
                    others = [e for e in all_evict_ents if e != ent]
                    q_ent = rng.choice(others)

                q_tmpl = rng.choice(QUERY_TEMPLATES[rel][self.query_key])
                q_ids = self.tok.encode(" " + q_tmpl.format(ent=q_ent)).ids
                # Distractor context in current window (about unrelated WikiText text — entity NOT present!)
                d_len = max(0, QUERY_PREFIX_LEN - len(q_ids))
                pref = (self._sample_distractor(rng, d_len) + q_ids)[-QUERY_PREFIX_LEN:]
                q_prefix[qi, QUERY_PREFIX_LEN - len(pref) :] = np.asarray(pref, dtype=np.int64)

                if rel == "serial":
                    ans_ids = self.tok.encode(" " + val).ids[:MAX_ANS_LEN]
                else:
                    ans_ids = (self.tok.encode(" " + val).ids + [self.period_id])[:MAX_ANS_LEN]
                q_ans[qi, : len(ans_ids)] = np.asarray(ans_ids, dtype=np.int64)
                q_ans_mask[qi, : len(ans_ids)] = 1.0
                q_needs_mem[qi] = 1.0
                q_align_chunk[qi] = int(info["chunk_idx"])
                q_align_pos[qi] = int(info["ans_start_pos"])

                if info["old_val"] is not None:
                    old_ids = (
                        self.tok.encode(" " + info["old_val"]).ids[:MAX_ANS_LEN]
                        if rel == "serial"
                        else (self.tok.encode(" " + info["old_val"]).ids + [self.period_id])[:MAX_ANS_LEN]
                    )
                    q_stale_ans[qi, : len(old_ids)] = np.asarray(old_ids, dtype=np.int64)
                    q_stale_len[qi] = len(old_ids)

        return {
            "chunks": chunks_tok,
            "verb_start_mask": verb_start_mask,
            "q_prefix": q_prefix,
            "q_ans": q_ans,
            "q_ans_mask": q_ans_mask,
            "q_stale_ans": q_stale_ans,
            "q_stale_len": q_stale_len,
            "q_needs_mem": q_needs_mem,
            "q_type": q_type,
            "q_align_chunk": q_align_chunk,
            "q_align_pos": q_align_pos,
        }

    def sample_batch(
        self,
        batch_size: int,
        rng: random.Random,
        n_chunks: int = 4,
        n_queries: int = 8,
        derange_keys: bool = False,
    ) -> dict[str, np.ndarray]:
        eps = [
            self.generate_episode(rng, n_chunks=n_chunks, n_queries=n_queries, derange_keys=derange_keys)
            for _ in range(batch_size)
        ]
        return {k: np.stack([ep[k] for ep in eps], axis=0) for k in eps[0].keys()}
