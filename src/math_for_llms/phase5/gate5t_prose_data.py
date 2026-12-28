"""Phase 5 — Gate 5T Track 5T.1: 10x Diverse-Template Open-Domain Prose Dataset + Disjoint Val Split.

Fixes Gate 5S.2's mid-training template overfitting discovery (`42.2–43.8%` peak at steps 500–750
dropping to `32.62%` at step 1000 due to `OpenDomainProseDataset`'s tiny `3–5` training templates)
by expanding ONLY the **training** template pool by `~8–10x` per relation (`112` init fact
templates, `84` overwrite fact templates, `112` query templates across all 4 relations; `1,600`
train entities) and introducing a strictly disjoint **validation** split (`100` val entities,
`12` val init / `8` val overwrite / `12` val query templates, disjoint `train.bin` tail slice)
for early stopping!

CRITICAL EVALUATION INTEGRITY GUARANTEE:
  - The held-out test split (`split="eval"`) MUST ALWAYS be the EXACT untouched
    `OpenDomainProseDataset("eval")` from `gate5p_prose_data.py` (`400` unseen eval entities,
    exact `eval_init` / `eval_overwrite` / `eval` query templates, `val.bin` WikiText-103
    distractors) — 100% bit-for-bit apples-to-apples with Gates `5P.1`, `5R.2`, and `5S.2`!
  - Programmatically verified ZERO entity, entity-word, fact-template, or query-template overlap
    across ALL three pairs: `train ∩ eval == 0`, `train ∩ val == 0`, `val ∩ eval == 0`!
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Tokenizer

from math_for_llms.phase5.gate5p_prose_data import (
    AFFILIATIONS,
    CHUNK_LEN,
    CITIES,
    DIVISIONS,
    EVAL_FIRST_NAMES,
    EVAL_LAST_NAMES,
    FACT_TEMPLATES as BASE_FACT_TEMPLATES,
    MAX_ANS_LEN,
    QTYPE_GIST_OVW,
    QTYPE_GIST_STD,
    QTYPE_LOCAL,
    QTYPE_VERBATIM,
    QUERY_PREFIX_LEN,
    QUERY_TEMPLATES as BASE_QUERY_TEMPLATES,
    TRAIN_FIRST_NAMES as BASE_TRAIN_FIRST_NAMES,
    TRAIN_LAST_NAMES as BASE_TRAIN_LAST_NAMES,
    VERB_SPAN_LEN,
    WT103_DIR,
    OpenDomainProseDataset,
    _filter_valid_values,
    _make_random_serial,
)

# ---------------------------------------------------------------------------
# Strictly Disjoint Entity Name Pools (TRAIN: 40x40=1600, VAL: 10x10=100, EVAL: 20x20=400)
# ---------------------------------------------------------------------------

TRAIN_FIRST_NAMES_5T = list(BASE_TRAIN_FIRST_NAMES) + [
    "Oliver", "Chloe", "Isaac", "Nora",
]
TRAIN_LAST_NAMES_5T = list(BASE_TRAIN_LAST_NAMES) + [
    "Morgan", "Cooper", "Hughes", "Warren",
]

VAL_FIRST_NAMES_5T = [
    "Bianca", "Desmond", "Fiona", "Graham", "Ingrid",
    "Malcolm", "Phoebe", "Quentin", "Serena", "Wesley",
]
VAL_LAST_NAMES_5T = [
    "Abbott", "Chambers", "Donovan", "Fletcher", "Gallagher",
    "Hendricks", "Jennings", "Lawson", "Morales", "Thornton",
]

# ---------------------------------------------------------------------------
# 10x Diverse Natural Prose Templates (TRAIN ONLY — 0 overlap with VAL & EVAL!)
#   Every fact template embeds `{ent}`, optionally `{yr}`, and ends strictly with `{val}.`
#   Every query template embeds `{ent}` and ends strictly with `Answer:`
# ---------------------------------------------------------------------------

DIVERSE_TRAIN_FACT_INIT: dict[str, list[str]] = {
    "location": list(BASE_FACT_TEMPLATES["location"]["train_init"]) + [
        "By {yr}, {ent} was coordinating regional field surveys out of {val}.",
        "Official staff rosters assign {ent} to the coastal branch situated in {val}.",
        "Throughout the {yr} program, {ent} maintained a permanent desk in {val}.",
        "Project correspondence lists {ent} as operating from the annex in {val}.",
        "A profile published in {yr} noted that {ent} manages testing facilities in {val}.",
        "Local partners collaborate directly with {ent} at the center in {val}.",
        "The instrumentation wing supervised by {ent} is stationed in {val}.",
        "During the {yr} review, {ent} reported from the municipal office in {val}.",
        "Personnel files indicate that {ent} holds an active residence and post in {val}.",
        "Funding grants from {yr} support the experimental lab run by {ent} in {val}.",
        "Visitors seeking {ent} are typically directed to the research campus in {val}.",
        "Since joining the consortium in {yr}, {ent} has worked primarily in {val}.",
        "Quarterly dispatches show {ent} overseeing field deployment in {val}.",
        "An archival ledger places the primary workshop of {ent} in {val}.",
        "As of {yr}, {ent} anchors the technical outpost located in {val}.",
        "Team briefings regularly connect with {ent} from the bureau in {val}.",
        "The engineering consortium bases the working unit of {ent} in {val}.",
        "Travel logs confirm that {ent} operates year-round out of {val}.",
        "Administrative records from {yr} list the station of {ent} in {val}.",
        "Colleagues know {ent} for directing the instrumentation site in {val}.",
        "The regional coordinator role held by {ent} is centered in {val}.",
        "In the {yr} annual digest, {ent} is credited with founding a branch in {val}.",
        "Operations led by {ent} have been headquartered since {yr} in {val}.",
        "Field bulletins routinely identify {ent} as the lead representative in {val}.",
        "The main analytical studio overseen by {ent} sits in {val}.",
        "A {yr} directory entry confirms that {ent} conducts daily research in {val}.",
        "Most of the collaborative trials run by {ent} take place in {val}.",
    ],
    "division": list(BASE_FACT_TEMPLATES["division"]["train_init"]) + [
        "In the {yr} organizational chart, {ent} is responsible for {val}.",
        "Peer reviews frequently highlight the leadership of {ent} in {val}.",
        "A dedicated laboratory staff reports to {ent} on matters of {val}.",
        "Budget allocations for {yr} put {ent} at the helm of {val}.",
        "Senior management tapped {ent} to guide all initiatives in {val}.",
        "Technical steering committees rely on {ent} to shape strategy for {val}.",
        "Across the campus, {ent} serves as principal coordinator of {val}.",
        "The {yr} prospectus identifies {ent} as director of {val}.",
        "Graduate fellows train under {ent} within the department of {val}.",
        "Weekly design reviews are chaired by {ent} for the team in {val}.",
        "Research priorities set by {ent} focus squarely on {val}.",
        "In {yr}, {ent} assumed operational command of the unit studying {val}.",
        "Executive summaries attribute recent breakthroughs by {ent} to work in {val}.",
        "The technical charter names {ent} as lead investigator for {val}.",
        "Project milestones signed by {ent} govern ongoing efforts in {val}.",
        "Within the engineering group, {ent} holds primary authority over {val}.",
        "An internal newsletter profiles {ent} as chief specialist in {val}.",
        "Since the {yr} launch, {ent} has built out the program dedicated to {val}.",
        "Staffing matrices pair {ent} with the core group advancing {val}.",
        "External advisors consult {ent} on technical standards for {val}.",
        "Under current guidelines, {ent} oversees staffing and budgets for {val}.",
        "The interdisciplinary branch guided by {ent} specializes in {val}.",
        "In {yr}, the governing board appointed {ent} to steer {val}.",
        "Laboratory protocols drafted by {ent} set the baseline for {val}.",
        "Annual symposium programs list {ent} as chair of {val}.",
        "Engineers working alongside {ent} concentrate their experiments on {val}.",
        "The applied sciences track led by {ent} centers on {val}.",
    ],
    "affiliation": list(BASE_FACT_TEMPLATES["affiliation"]["train_init"]) + [
        "Contract documents from {yr} place {ent} on the payroll of {val}.",
        "Visiting lectures identify {ent} as a senior fellow representing {val}.",
        "In {yr}, {ent} accepted a permanent research post inside {val}.",
        "Staff directories confirm that {ent} holds an active appointment with {val}.",
        "Joint patent applications list {ent} as an inventor employed by {val}.",
        "Press releases from {yr} describe {ent} as chief scientist at {val}.",
        "The advisory roster links {ent} directly to the leadership of {val}.",
        "Since {yr}, {ent} has contributed full-time research under {val}.",
        "Academic citations routinely pair the name of {ent} with {val}.",
        "A {yr} grant agreement designates {ent} as lead contact for {val}.",
        "Industry panels frequently invite {ent} on behalf of {val}.",
        "Official badges and credentials connect {ent} to {val}.",
        "During the {yr} audit, {ent} appeared on the technical roster of {val}.",
        "Colleagues regard {ent} as a longstanding pillar of {val}.",
        "The research portfolio of {ent} is sponsored directly by {val}.",
        "Public filings from {yr} register {ent} as a director within {val}.",
        "Keynote introductions routinely announce {ent} as affiliated with {val}.",
        "Collaborative agreements name {ent} as the principal delegate from {val}.",
        "Employment verifications tie {ent} to the engineering staff at {val}.",
        "For the {yr} cycle, {ent} served on the governing council of {val}.",
        "Published white papers credit {ent} as a member of {val}.",
        "The scientific board includes {ent} as a full representative of {val}.",
        "Annual reports from {yr} feature {ent} among the senior fellows of {val}.",
        "In regulatory correspondence, {ent} signs as an officer of {val}.",
        "Technical briefings list {ent} as holding a chair inside {val}.",
        "Partnerships negotiated by {ent} are executed through {val}.",
        "Personnel summaries confirm that {ent} operates under the banner of {val}.",
    ],
    "serial": list(BASE_FACT_TEMPLATES["serial"]["train_init"]) + [
        "Inventory tags from {yr} match the bench analyzer of {ent} to {val}.",
        "The laboratory checkout sheet assigns {ent} hardware token {val}.",
        "Calibration records filed in {yr} link {ent} with unit code {val}.",
        "Equipment tracking logs register {ent} under asset identifier {val}.",
        "Facility stewards issued {ent} the portable diagnostic code {val}.",
        "Quality assurance forms bind the workstation of {ent} to serial {val}.",
        "In {yr}, procurement tagged the primary rig for {ent} as {val}.",
        "Access control records associate {ent} with verification tag {val}.",
        "The electronics vault lists {ent} as custodian of serial {val}.",
        "Inspection certificates from {yr} pair {ent} with instrument tag {val}.",
        "Field kit manifests assign {ent} the telemetry serial {val}.",
        "Technical support files identify the console used by {ent} as {val}.",
    ],
}

DIVERSE_TRAIN_FACT_OVERWRITE: dict[str, list[str]] = {
    "location": list(BASE_FACT_TEMPLATES["location"]["train_overwrite"]) + [
        "By late {yr}, {ent} had shifted the entire laboratory footprint to {val}.",
        "A fresh operational directive sent {ent} to open the new base in {val}.",
        "Subsequent travel dispatches show that {ent} reestablished operations in {val}.",
        "After closing the former site in {yr}, {ent} moved all staff to {val}.",
        "Revised headquarters filings confirm that {ent} now directs work from {val}.",
        "Following an infrastructure upgrade, {ent} relocated the primary studio to {val}.",
        "In a {yr} geographic shift, {ent} transferred daily administration to {val}.",
        "The latest regional bulletin lists {ent} as having moved to {val}.",
        "Soon afterward, {ent} consolidated field offices into a single hub in {val}.",
        "An updated directory from {yr} places the active desk of {ent} in {val}.",
        "Rather than staying put, {ent} shifted the testing station over to {val}.",
        "Post-merger logistics brought {ent} and the research crew to {val}.",
        "Effective in {yr}, {ent} moved the engineering headquarters over to {val}.",
        "Internal transfer notices record that {ent} now operates out of {val}.",
        "When the lease expired, {ent} transitioned the branch to {val}.",
        "A {yr} relocation order reassigned the main hub of {ent} to {val}.",
        "Recent field reports confirm that {ent} has settled operations in {val}.",
        "Following the strategic realignment, {ent} set up the active office in {val}.",
        "In {yr}, {ent} migrated the entire operational center to {val}.",
        "Updated contact sheets now route inquiries for {ent} to {val}.",
        "After the restructuring announcement, {ent} established the new base in {val}.",
    ],
    "division": list(BASE_FACT_TEMPLATES["division"]["train_overwrite"]) + [
        "Effective in {yr}, {ent} handed off prior duties to direct {val}.",
        "A new management slate assigned {ent} to spearhead {val}.",
        "Following a strategic pivot in {yr}, {ent} transitioned into leading {val}.",
        "Revised project charters place {ent} at the head of {val}.",
        "In a subsequent rotation, {ent} moved over to supervise {val}.",
        "Updated organizational charts from {yr} list {ent} as chair of {val}.",
        "After stepping down from the old track, {ent} took charge of {val}.",
        "The executive committee later redirected {ent} to oversee {val}.",
        "By {yr}, {ent} had shifted technical focus entirely toward {val}.",
        "A mid-cycle reassignment put {ent} in command of {val}.",
        "Recent briefings note that {ent} now manages the unit for {val}.",
        "Following the {yr} realignment, {ent} became lead director of {val}.",
        "Internal memos confirm that {ent} switched portfolios to run {val}.",
        "Under the latest mandate, {ent} assumed responsibility for {val}.",
        "After the departmental split in {yr}, {ent} elected to lead {val}.",
        "New staffing announcements name {ent} as the incoming head of {val}.",
        "In a {yr} portfolio change, {ent} took over research operations in {val}.",
        "Board minutes from {yr} show {ent} rotating into leadership of {val}.",
        "Subsequent program reviews credit {ent} with newly directing {val}.",
        "To meet new goals, {ent} moved away from past tasks to guide {val}.",
        "A recent leadership bulletin assigns {ent} to coordinate {val}.",
    ],
    "affiliation": list(BASE_FACT_TEMPLATES["affiliation"]["train_overwrite"]) + [
        "In {yr}, {ent} resigned from the earlier institute to join {val}.",
        "A career move in {yr} brought {ent} onto the executive staff of {val}.",
        "Subsequent press notices announce that {ent} has moved to {val}.",
        "After concluding the prior contract, {ent} accepted a chair at {val}.",
        "Revised biographical notes now link {ent} exclusively with {val}.",
        "Following an industry transition in {yr}, {ent} took a senior post at {val}.",
        "New corporate filings show {ent} stepping into a leadership role at {val}.",
        "By late {yr}, {ent} had transferred full-time credentials to {val}.",
        "An updated staff registry lists {ent} as newly employed by {val}.",
        "Departing the former consortium, {ent} signed an agreement with {val}.",
        "In a {yr} appointment notice, {ent} formally joined the ranks of {val}.",
        "Recent conference bios identify {ent} as having transitioned to {val}.",
        "Following the reorganization, {ent} moved professional affiliation to {val}.",
        "A {yr} recruitment announcement confirmed that {ent} now represents {val}.",
        "After the previous grant closed, {ent} shifted employment over to {val}.",
        "Updated faculty rosters now record {ent} as a member of {val}.",
        "In {yr}, {ent} left the old center behind to work for {val}.",
        "Public announcements confirm that {ent} has taken up a fellowship at {val}.",
        "Subsequent filings place {ent} on the engineering board of {val}.",
        "A recent transfer memorandum shows {ent} moving over to {val}.",
        "Effective in {yr}, {ent} aligned all research duties with {val}.",
    ],
    "serial": list(BASE_FACT_TEMPLATES["serial"]["train_overwrite"]) + [
        "Following a firmware recall in {yr}, {ent} switched to serial {val}.",
        "A routine bench upgrade issued {ent} the new hardware code {val}.",
        "Revised security logs rebind the console of {ent} to tag {val}.",
        "After decommissioning the older unit, {ent} received serial {val}.",
        "In {yr}, asset management replaced the badge for {ent} with {val}.",
        "Updated calibration sheets assign {ent} the fresh identifier {val}.",
        "Following maintenance in {yr}, {ent} logged replacement code {val}.",
        "Procurement records show {ent} now carries instrument serial {val}.",
        "A {yr} equipment audit reassigned {ent} to verification serial {val}.",
        "The latest hardware ledger updates the token of {ent} to {val}.",
    ],
}

DIVERSE_TRAIN_QUERY: dict[str, list[str]] = {
    "location": list(BASE_QUERY_TEMPLATES["location"]["train"]) + [
        "Which municipality currently serves as the office hub of {ent}? Answer:",
        "Name the city where {ent} directs daily operations. Answer:",
        "From what city does {ent} presently run the research branch? Answer:",
        "Identify the current city hosting the studio of {ent}. Answer:",
        "Where are the main operations of {ent} headquartered today? Answer:",
        "Which city is listed as the active site for {ent}? Answer:",
        "State the city where {ent} is stationed right now. Answer:",
        "What city now houses the field office of {ent}? Answer:",
        "Where has {ent} established the active laboratory base? Answer:",
        "Which city does {ent} currently operate out of? Answer:",
        "Give the present headquarters city for {ent}. Answer:",
        "In which city is the engineering desk of {ent} located now? Answer:",
        "What is the active branch city assigned to {ent}? Answer:",
        "Where can colleagues find the primary workshop of {ent}? Answer:",
        "Which city anchors the current technical outpost of {ent}? Answer:",
        "Specify the city where {ent} maintains the working campus. Answer:",
        "What city holds the current research station of {ent}? Answer:",
        "Where is the active testing facility led by {ent} situated? Answer:",
        "Which city serves today as the operational base for {ent}? Answer:",
        "Report the current city of assignment for {ent}. Answer:",
        "What city is now home to the laboratory run by {ent}? Answer:",
        "Where does {ent} presently coordinate regional operations? Answer:",
        "Which city appears on the latest roster for {ent}? Answer:",
        "Name the active location city for {ent}. Answer:",
        "In what municipality does {ent} now keep headquarters? Answer:",
        "Which city currently hosts the instrumentation site of {ent}? Answer:",
        "Where is the present working office of {ent} found? Answer:",
        "What city is the most recent base for {ent}? Answer:",
    ],
    "division": list(BASE_QUERY_TEMPLATES["division"]["train"]) + [
        "Name the research portfolio currently led by {ent}. Answer:",
        "Which technical program does {ent} presently command? Answer:",
        "What specialist unit is now chaired by {ent}? Answer:",
        "Identify the engineering discipline directed by {ent}. Answer:",
        "Which research track is currently overseen by {ent}? Answer:",
        "State the division that {ent} heads today. Answer:",
        "What applied science area does {ent} currently steer? Answer:",
        "Which technical unit reports to {ent} right now? Answer:",
        "Give the active research domain led by {ent}. Answer:",
        "What division is currently under the authority of {ent}? Answer:",
        "Which specialty group does {ent} coordinate now? Answer:",
        "Report the current technical field directed by {ent}. Answer:",
        "What program area is {ent} responsible for today? Answer:",
        "Which scientific unit is presently guided by {ent}? Answer:",
        "Specify the division currently run by {ent}. Answer:",
        "What technical specialty does {ent} currently manage? Answer:",
        "Which laboratory group is now headed by {ent}? Answer:",
        "Name the current field of leadership for {ent}. Answer:",
        "What research unit has {ent} been assigned to direct? Answer:",
        "Which division sits under the supervision of {ent} now? Answer:",
        "What is the active technical focus led by {ent}? Answer:",
        "Which research branch does {ent} chair today? Answer:",
        "State the portfolio currently directed by {ent}. Answer:",
        "What specialist domain does {ent} now oversee? Answer:",
        "Which engineering unit is led by {ent} at present? Answer:",
        "Identify the latest research group headed by {ent}. Answer:",
        "What scientific track does {ent} currently supervise? Answer:",
        "Which technical portfolio belongs to {ent} now? Answer:",
    ],
    "affiliation": list(BASE_QUERY_TEMPLATES["affiliation"]["train"]) + [
        "Name the institution currently employing {ent}. Answer:",
        "Which research organization is {ent} currently a member of? Answer:",
        "What center currently lists {ent} on its roster? Answer:",
        "Identify the current employer of {ent}. Answer:",
        "Which organization holds the active appointment of {ent}? Answer:",
        "State the institution with which {ent} is presently affiliated. Answer:",
        "What foundation or laboratory currently sponsors {ent}? Answer:",
        "Which company or institute does {ent} now serve? Answer:",
        "Give the current organizational home of {ent}. Answer:",
        "What research center does {ent} currently belong to? Answer:",
        "Which institution has {ent} most recently joined? Answer:",
        "Report the current employer organization for {ent}. Answer:",
        "What consortium or lab lists {ent} as staff today? Answer:",
        "Which organization currently hosts the fellowship of {ent}? Answer:",
        "Specify the institute that presently employs {ent}. Answer:",
        "What organization does {ent} currently sign for? Answer:",
        "Which research entity is now paired with {ent}? Answer:",
        "Name the organization where {ent} presently holds a post. Answer:",
        "What institute is {ent} working at right now? Answer:",
        "Which body currently holds the credentials of {ent}? Answer:",
        "What is the active employer listed for {ent}? Answer:",
        "Which laboratory or consortium employs {ent} today? Answer:",
        "State the current organization represented by {ent}. Answer:",
        "What research outfit does {ent} work under now? Answer:",
        "Which institution currently pays {ent}? Answer:",
        "Identify the present organizational link of {ent}. Answer:",
        "What group has {ent} most recently aligned with? Answer:",
        "Which center currently holds the chair of {ent}? Answer:",
    ],
    "serial": list(BASE_QUERY_TEMPLATES["serial"]["train"]) + [
        "Which asset serial is currently bound to {ent}? Answer:",
        "Give the active hardware identifier assigned to {ent}. Answer:",
        "What equipment code is currently listed for {ent}? Answer:",
        "Identify the latest verification tag issued to {ent}. Answer:",
        "Which instrument serial belongs to {ent} right now? Answer:",
        "State the active console serial registered for {ent}. Answer:",
        "What badge identifier is presently assigned to {ent}? Answer:",
        "Provide the current hardware token code for {ent}. Answer:",
        "Which telemetry serial is linked to {ent} now? Answer:",
        "Report the active bench unit code held by {ent}. Answer:",
        "What calibration serial is currently on file for {ent}? Answer:",
        "Which diagnostic code was most recently issued to {ent}? Answer:",
        "Name the exact serial tag currently held by {ent}. Answer:",
    ],
}

# ---------------------------------------------------------------------------
# Strictly Disjoint VALIDATION Templates (0 overlap with TRAIN and 0 overlap with EVAL!)
# ---------------------------------------------------------------------------

VAL_FACT_INIT_5T: dict[str, list[str]] = {
    "location": [
        "Dispatch archives from {yr} confirm that {ent} operates a coastal office in {val}.",
        "Regional field charters situate the analytical post of {ent} in {val}.",
        "A quarterly monograph from {yr} locates the laboratory of {ent} in {val}.",
    ],
    "division": [
        "The {yr} technical handbook designates {ent} as coordinator of {val}.",
        "Departmental records task {ent} with steering experimental work on {val}.",
        "Committee filings from {yr} credit {ent} with overseeing {val}.",
    ],
    "affiliation": [
        "Charter rolls from {yr} record {ent} as a senior researcher with {val}.",
        "Board announcements associate {ent} with the permanent staff of {val}.",
        "In {yr}, {ent} took a principal research seat inside {val}.",
    ],
    "serial": [
        "Bench logs from {yr} pair the portable unit of {ent} with serial {val}.",
        "Asset tags bind the calibration station of {ent} to code {val}.",
        "Security dossiers record the hardware badge of {ent} as {val}.",
    ],
}

VAL_FACT_OVERWRITE_5T: dict[str, list[str]] = {
    "location": [
        "Following the {yr} expansion, {ent} transferred regional duties over to {val}.",
        "A later operational memo moved the desk of {ent} permanently to {val}.",
    ],
    "division": [
        "Under the {yr} reorganization, {ent} pivoted to direct {val}.",
        "A subsequent committee mandate reassigned {ent} to chair {val}.",
    ],
    "affiliation": [
        "After the {yr} transition, {ent} moved into a permanent role with {val}.",
        "Updated registry notes show {ent} departing to join {val}.",
    ],
    "serial": [
        "Following a {yr} bench swap, {ent} was reissued hardware tag {val}.",
        "The revised asset registry updates the unit of {ent} to serial {val}.",
    ],
}

VAL_QUERY_5T: dict[str, list[str]] = {
    "location": [
        "Which city presently hosts the active office of {ent}? Answer:",
        "What municipality is now listed as the operational hub for {ent}? Answer:",
        "Where is the current branch station of {ent} located? Answer:",
    ],
    "division": [
        "Which scientific portfolio is presently coordinated by {ent}? Answer:",
        "What experimental unit does {ent} currently steer? Answer:",
        "Which research track is now chaired by {ent}? Answer:",
    ],
    "affiliation": [
        "Which research institute presently counts {ent} on staff? Answer:",
        "What organization currently holds the appointment of {ent}? Answer:",
        "Which institution is now linked with {ent}? Answer:",
    ],
    "serial": [
        "What exact hardware tag is currently registered for {ent}? Answer:",
        "State the active calibration code bound to {ent}. Answer:",
        "Which bench serial is presently on file for {ent}? Answer:",
    ],
}


def verify_three_way_disjointness() -> dict[str, Any]:
    """Programmatically assert ZERO entity, entity-word, fact-template, or query-template overlap across train/val/eval."""
    tr_ents = {f"{fn} {ln}" for fn in TRAIN_FIRST_NAMES_5T for ln in TRAIN_LAST_NAMES_5T}
    va_ents = {f"{fn} {ln}" for fn in VAL_FIRST_NAMES_5T for ln in VAL_LAST_NAMES_5T}
    ev_ents = {f"{fn} {ln}" for fn in EVAL_FIRST_NAMES for ln in EVAL_LAST_NAMES}

    tr_words = set(TRAIN_FIRST_NAMES_5T) | set(TRAIN_LAST_NAMES_5T)
    va_words = set(VAL_FIRST_NAMES_5T) | set(VAL_LAST_NAMES_5T)
    ev_words = set(EVAL_FIRST_NAMES) | set(EVAL_LAST_NAMES)

    tr_fi = {t for lst in DIVERSE_TRAIN_FACT_INIT.values() for t in lst}
    tr_fo = {t for lst in DIVERSE_TRAIN_FACT_OVERWRITE.values() for t in lst}
    tr_q = {t for lst in DIVERSE_TRAIN_QUERY.values() for t in lst}

    va_fi = {t for lst in VAL_FACT_INIT_5T.values() for t in lst}
    va_fo = {t for lst in VAL_FACT_OVERWRITE_5T.values() for t in lst}
    va_q = {t for lst in VAL_QUERY_5T.values() for t in lst}

    ev_fi = {t for rel in BASE_FACT_TEMPLATES.values() for t in rel["eval_init"]}
    ev_fo = {t for rel in BASE_FACT_TEMPLATES.values() for t in rel["eval_overwrite"]}
    ev_q = {t for rel in BASE_QUERY_TEMPLATES.values() for t in rel["eval"]}

    tr_f = tr_fi | tr_fo
    va_f = va_fi | va_fo
    ev_f = ev_fi | ev_fo

    # Also check lowercase normalized strings so no accidental casing duplicate exists!
    def _norm(s: set[str]) -> set[str]:
        return {" ".join(x.strip().lower().split()) for x in s}

    overlaps = {
        "train_eval_entities": len(tr_ents & ev_ents),
        "train_val_entities": len(tr_ents & va_ents),
        "val_eval_entities": len(va_ents & ev_ents),
        "train_eval_entity_words": len(tr_words & ev_words),
        "train_val_entity_words": len(tr_words & va_words),
        "val_eval_entity_words": len(va_words & ev_words),
        "train_eval_fact_templates": len(_norm(tr_f) & _norm(ev_f)),
        "train_val_fact_templates": len(_norm(tr_f) & _norm(va_f)),
        "val_eval_fact_templates": len(_norm(va_f) & _norm(ev_f)),
        "train_eval_query_templates": len(_norm(tr_q) & _norm(ev_q)),
        "train_val_query_templates": len(_norm(tr_q) & _norm(va_q)),
        "val_eval_query_templates": len(_norm(va_q) & _norm(ev_q)),
    }
    for k, v in overlaps.items():
        assert v == 0, f"Overlap violation: {k} = {v}"

    # Verify structural invariants on all templates
    for name, d in (
        ("train_init", DIVERSE_TRAIN_FACT_INIT),
        ("train_ovw", DIVERSE_TRAIN_FACT_OVERWRITE),
        ("val_init", VAL_FACT_INIT_5T),
        ("val_ovw", VAL_FACT_OVERWRITE_5T),
    ):
        for rel, lst in d.items():
            assert len(lst) == len(set(lst)), f"Duplicate template in {name}.{rel}"
            for t in lst:
                assert "{ent}" in t and t.endswith("{val}."), f"Bad fact template in {name}.{rel}: {t}"
    for name, d in (("train_q", DIVERSE_TRAIN_QUERY), ("val_q", VAL_QUERY_5T)):
        for rel, lst in d.items():
            assert len(lst) == len(set(lst)), f"Duplicate query template in {name}.{rel}"
            for t in lst:
                assert "{ent}" in t and t.endswith("Answer:"), f"Bad query template in {name}.{rel}: {t}"

    return {
        "n_train_entities": len(tr_ents),
        "n_val_entities": len(va_ents),
        "n_eval_entities": len(ev_ents),
        "n_train_fact_init_templates": len(tr_fi),
        "n_train_fact_overwrite_templates": len(tr_fo),
        "n_train_query_templates": len(tr_q),
        "n_val_fact_init_templates": len(va_fi),
        "n_val_fact_overwrite_templates": len(va_fo),
        "n_val_query_templates": len(va_q),
        "n_eval_fact_init_templates": len(ev_fi),
        "n_eval_fact_overwrite_templates": len(ev_fo),
        "n_eval_query_templates": len(ev_q),
        "per_rel_train_counts": {
            rel: {
                "init": len(DIVERSE_TRAIN_FACT_INIT[rel]),
                "overwrite": len(DIVERSE_TRAIN_FACT_OVERWRITE[rel]),
                "query": len(DIVERSE_TRAIN_QUERY[rel]),
            }
            for rel in ("location", "division", "affiliation", "serial")
        },
        "overlaps": overlaps,
        "all_zero_overlap": all(v == 0 for v in overlaps.values()),
    }


class DiverseProseDataset5T(OpenDomainProseDataset):
    """10x Diverse-Template Train + Strictly Disjoint Val dataset for Gate 5T Track 5T.1.

    For held-out testing (`eval`), ALWAYS instantiate `OpenDomainProseDataset("eval")` directly
    so the held-out benchmark is 100% bit-for-bit identical to Gates 5P.1, 5R.2, and 5S.2!
    """

    def __init__(self, split: str = "train", wt103_dir: Path = WT103_DIR) -> None:
        assert split in ("train", "val"), "Use OpenDomainProseDataset('eval') directly for held-out test!"
        self.split = split
        self.tok = Tokenizer.from_file(str(wt103_dir / "tokenizer.json"))
        self.vocab_size = int(self.tok.get_vocab_size())
        self.pad_id = 0
        self.period_id = self.tok.encode(".").ids[0]

        # Strictly partition train.bin so `val` NEVER touches `val.bin` (reserved exclusively for held-out eval)!
        full_train_bin = np.memmap(str(wt103_dir / "train.bin"), dtype=np.uint16, mode="r")
        val_tail = 500_000
        if split == "train":
            self.distractor_tokens = full_train_bin[:-val_tail]
            self.entities = [f"{fn} {ln}" for fn in TRAIN_FIRST_NAMES_5T for ln in TRAIN_LAST_NAMES_5T]
            self._fact_init_pool = DIVERSE_TRAIN_FACT_INIT
            self._fact_ovw_pool = DIVERSE_TRAIN_FACT_OVERWRITE
            self._query_pool = DIVERSE_TRAIN_QUERY
        else:
            self.distractor_tokens = full_train_bin[-val_tail:]
            self.entities = [f"{fn} {ln}" for fn in VAL_FIRST_NAMES_5T for ln in VAL_LAST_NAMES_5T]
            self._fact_init_pool = VAL_FACT_INIT_5T
            self._fact_ovw_pool = VAL_FACT_OVERWRITE_5T
            self._query_pool = VAL_QUERY_5T

        self.cities = _filter_valid_values(self.tok, CITIES, 2, 5)
        self.divisions = _filter_valid_values(self.tok, DIVISIONS, 2, 5)
        self.affiliations = _filter_valid_values(self.tok, AFFILIATIONS, 2, 5)
        assert len(self.cities) >= 32 and len(self.divisions) >= 20 and len(self.affiliations) >= 16

    def generate_episode(
        self,
        rng: random.Random,
        n_chunks: int = 4,
        n_queries: int = 8,
        derange_keys: bool = False,
    ) -> dict[str, Any]:
        """Exact same episode protocol as `OpenDomainProseDataset`, using `self._fact_*_pool` & `self._query_pool`."""
        n_evict_ents = max(4, n_chunks * 2)
        chosen_ents = rng.sample(self.entities, n_evict_ents + 2)
        evict_ents = chosen_ents[:n_evict_ents]
        local_ents = chosen_ents[n_evict_ents:]
        gist_rels = ("location", "division", "affiliation")

        facts: dict[tuple[str, str], dict[str, Any]] = {}
        chunk_fact_specs: list[list[tuple[str, str, str, bool]]] = [[] for _ in range(n_chunks)]
        ent_idx = 0
        initial_gist_keys: list[tuple[str, str]] = []
        serial_keys: list[tuple[str, str]] = []

        for c in range(n_chunks):
            e1 = evict_ents[ent_idx % len(evict_ents)]
            ent_idx += 1
            r1 = gist_rels[(c + rng.randint(0, 2)) % 3]
            v1 = self._sample_value(r1, rng)
            chunk_fact_specs[c].append((e1, r1, v1, False))
            initial_gist_keys.append((e1, r1))

            if c >= 1 and initial_gist_keys and (c % 2 == 1 or c == n_chunks - 1):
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

            if c % 2 == 0 or (n_chunks >= 4 and c == n_chunks - 1):
                se = evict_ents[(ent_idx + c) % len(evict_ents)]
                if (se, "serial") in serial_keys:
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

        chunks_tok = np.full((n_chunks, CHUNK_LEN), self.pad_id, dtype=np.int64)
        verb_start_mask = np.zeros((n_chunks, CHUNK_LEN), dtype=np.float32)

        for c in range(n_chunks):
            toks: list[int] = []
            toks.extend(self._sample_distractor(rng, rng.randint(12, 22)))

            for (ent, rel, val, is_ovw) in chunk_fact_specs[c]:
                yr = rng.randint(2018, 2026)
                tmpl_list = self._fact_ovw_pool[rel] if is_ovw else self._fact_init_pool[rel]
                tmpl = rng.choice(tmpl_list)
                s_ids, ans_off, ans_len = self._encode_fact_sentence(tmpl, ent, val, yr)
                if len(toks) + len(s_ids) + 4 > CHUNK_LEN:
                    continue
                base_pos = len(toks)
                toks.extend(s_ids)
                ans_start = base_pos + ans_off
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
                    verb_start_mask[c, ans_start - 1] = 1.0

                rem = CHUNK_LEN - len(toks)
                if rem > 16:
                    toks.extend(self._sample_distractor(rng, min(rng.randint(8, 16), rem - 4)))

            if len(toks) < CHUNK_LEN:
                toks.extend(self._sample_distractor(rng, CHUNK_LEN - len(toks)))
            chunks_tok[c, :] = np.asarray(toks[:CHUNK_LEN], dtype=np.int64)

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
                fact_tmpl = rng.choice(self._fact_init_pool[rel])
                fact_ids, _, _ = self._encode_fact_sentence(fact_tmpl, ent, val, yr)
                q_tmpl = rng.choice(self._query_pool[rel])
                q_ids = self.tok.encode(" " + q_tmpl.format(ent=ent)).ids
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

                q_tmpl = rng.choice(self._query_pool[rel])
                q_ids = self.tok.encode(" " + q_tmpl.format(ent=q_ent)).ids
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
