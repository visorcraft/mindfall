#!/usr/bin/env python3
"""Generate a deterministic, commercial-clean, zero-leakage synthetic SFT dataset
targeting Temporal Reasoning, Multi-Session Counting/Aggregation, Speaker/Preference
Evolution, Knowledge Updates, and Minimal Evidence-Deletion Abstention Twins.

Implements Codex #864 Rank 1 (Algebraic Temporal/Speaker/Counting Invariance) and
Rank 4 (Minimal Evidence-Deletion `(D+, D-)` Twins) in the exact Mindfall SFT schema
consumed by BOTH `train/train_approach2_mongrel_kv_lora.py` (`--train-data` and
`--extra-sft-data`) AND `train/run_onpolicy_boundary_dpo.py` (`--train-data`).

Family proportions (default `n_rows=1000`):
  1. `temporal_reasoning`       (25%): dated multi-session events with meaning-preserving
     slot-reordering twins (`slot_reorder_t0`) and meaning-flipping date-swap twins
     (`date_swap_t1`).
  2. `multi_session_counting`   (25%): distinct items/events across 3-6 sessions with
     duplicate re-mention invariance twins (`dup_mention_t0`), distinct-addition flip
     twins (`distinct_add_t1`), numeric sums, and multi-session item lists.
  3. `speaker_preference`       (15%): user vs assistant speaker-flip twins
     (`speaker_flip_t1`) and preference/constraint evolution applied to new choices.
  4. `knowledge_update`         (10%): dated supersession placed out of buffer order
     with both `slot_reorder_t0` and `date_swap_t1` twins so chronology beats slot recency.
  5. `minimal_deletion_abstain` (25%): 1:1 minimal evidence-deletion `(D+, D-)` twins
     built by deleting ONLY the indispensable fact sentence from a `D+` multi-session
     haystack while preserving identical dates, distractors, and topical chatter.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import datetime as dt
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple


DOMAIN_NAME = "synthetic_temporal_multisession"
ABSTAIN_GOLD_TEXT = "I cannot determine the answer from the available memory records."
DEFAULT_CHUNKS_PER_ROW = 8
MIN_CHUNKS_PER_ROW = 6
MAX_CHUNKS_PER_ROW = 12
CHUNK_ID_POOL_MAX = 40

# Mirrors `train/run_onpolicy_boundary_dpo.py` forbidden leakage markers.
_FORBIDDEN_META_MARKERS: Tuple[str, ...] = (
    "longmemeval",
    "hotpotqa",
    "2wiki",
    "longbench",
    "locomo",
    "locked_eval",
    "locked_120",
    "locked_372",
    "gencap",
)

_NORM_Q_RE = re.compile(r"[^\w\s]+", re.UNICODE)


# ---------------------------------------------------------------------------
# Commercial-clean synthetic entity / event pools (100% original vocabulary)
# ---------------------------------------------------------------------------

_WORKSHOPS: Tuple[str, ...] = (
    "stoneware wheel throwing",
    "sourdough rye baking",
    "cyanotype printmaking",
    "botanical watercolor sketching",
    "bentwood stool joinery",
    "linocut block carving",
    "indigo shibori dyeing",
    "hand-bound sketchbook stitching",
    "copper enamel firing",
    "wildflower foraging walk",
    "acoustic ukulele setup",
    "fermented miso making",
    "stained glass soldering",
    "beeswax taper dipping",
    "dry-stone wall building",
    "charcoal portrait shading",
)

_TRAILS: Tuple[str, ...] = (
    "Alder Brook Loop",
    "Basalt Ridge Spur",
    "Cedar Hollow Path",
    "Driftwood Cove Trail",
    "Elderberry Bluff Track",
    "Fern Canyon Overlook",
    "Granite Basin Circuit",
    "Hemlock Creek Walk",
    "Juniper Saddle Route",
    "Kestrel Point Ridge",
    "Larch Meadow Loop",
    "Mossy Gorge Trail",
    "Osprey Marsh Boardwalk",
    "Pebble Shoal Track",
    "Quartz Bench Spur",
    "Rowan Valley Path",
)

_BOOKS: Tuple[str, ...] = (
    "Harbors of the North Wind",
    "The Cartographer's Lantern",
    "Salt and Timber Chronicles",
    "Orchard Skies in Autumn",
    "Clockwork Tides of Veren",
    "Letters from a Mountain Mill",
    "A Field Guide to Quiet Rivers",
    "The Glassmaker's Ledger",
    "Footsteps Along the Canal",
    "Winter Seeds and Stone",
    "Notes from the Cedar Observatory",
    "The Weaver's Almanac",
    "Bridges Over Red Clay",
    "Signals in the Fog",
    "The Mariner's Notebook",
    "Sketches of Distant Valleys",
)

_TOWNS: Tuple[str, ...] = (
    "Bramford",
    "Corbridge",
    "Dunhaven",
    "Elmsworth",
    "Fallowby",
    "Grimsdale",
    "Harrowfen",
    "Ilkerton",
    "Keldwick",
    "Larkmere",
    "Marlowton",
    "Norbridge",
    "Oakhaven",
    "Penworthy",
    "Redbourne",
    "Staverton",
)

# Every 3rd element is a real physical place suitable for "Stopped by <place>" / "near <place>".
_EVENTS: Tuple[Tuple[str, str, str], ...] = (
    ("renewed my library pass", "renewing my library pass", "the municipal archive branch"),
    ("tuned my upright piano", "tuning my upright piano", "the neighborhood music shop"),
    ("adopted a calico shelter cat", "adopting a calico shelter cat", "the eastside rescue center"),
    ("repaired the greenhouse latch", "repairing the greenhouse latch", "the corner hardware store"),
    ("submitted my community garden plot form", "submitting my community garden plot form", "the neighborhood co-op office"),
    ("replaced the bicycle brake cables", "replacing the bicycle brake cables", "the corner cycle workshop"),
    ("framed my mountain ink drawing", "framing my mountain ink drawing", "the oak framing studio"),
    ("installed the rainwater barrel", "installing the rainwater barrel", "the hillside garden nursery"),
    ("hosted a board-game evening", "hosting a board-game evening", "the community game cafe"),
    ("planted three heirloom fig saplings", "planting three heirloom fig saplings", "the south orchard nursery"),
    ("calibrated my espresso grinder", "calibrating my espresso grinder", "the downtown coffee roastery"),
    ("finished wiring the porch sconce", "finishing wiring the porch sconce", "the electrical supply shop"),
    ("donated two crates of winter coats", "donating two crates of winter coats", "the community hall drive"),
    ("entered the Saturday kayak paddle", "entering the Saturday kayak paddle", "the upper canal boathouse"),
    ("built a raised cedar compost bin", "building a raised cedar compost bin", "the local lumber yard"),
    ("attended the evening starlight lecture", "attending the evening starlight lecture", "the hilltop planetarium"),
)

_DISTRACTOR_SNIPPETS: Tuple[Tuple[str, str], ...] = (
    (
        "I organized the pantry spice jars by alphabet today and tossed out two expired packets of paprika.",
        "Nice work keeping the kitchen tidy; labeling the lids makes weeknight cooking faster.",
    ),
    (
        "The drizzle kept me indoors this afternoon, so I patched a loose hem on my canvas rain jacket.",
        "A quick hand-stitch usually holds up well on heavy canvas outerwear.",
    ),
    (
        "I swapped the batteries in both hallway smoke detectors and checked the test chimes.",
        "Good habit to test those on a regular schedule.",
    ),
    (
        "My neighbor dropped off a basket of tart green plums from their backyard tree.",
        "Green plums make a bright jam or a crisp tart filling.",
    ),
    (
        "I backed up my scanned family postcards onto an external solid-state drive tonight.",
        "Keeping an offline copy protects old scans against accidental loss.",
    ),
    (
        "I oiled the wooden salad bowls with food-grade mineral oil before putting them away.",
        "That keeps hardwood bowls from drying out and cracking.",
    ),
    (
        "Traffic along the river bridge was slow this morning because crews repainted the lane stripes.",
        "Fresh reflective paint definitely helps during rainy evening commutes.",
    ),
    (
        "I swept the dry pine needles off the front steps and rinsed the welcome mat.",
        "Clearing pine needles early keeps walkways from getting slick.",
    ),
    (
        "I tightened the loose brass hinges on the linen closet door before lunch.",
        "A quick turn with a screwdriver usually stops cabinet doors from sagging.",
    ),
    (
        "I sorted the loose metric washers in the workbench drawer into labeled tins.",
        "Keeping small hardware sorted saves time on weekend repairs.",
    ),
    (
        "I wiped the condensation off the greenhouse glass panels after the morning fog lifted.",
        "Good airflow helps keep indoor glass panels clear on damp mornings.",
    ),
    (
        "I refilled the backyard cedar bird feeder with hulled sunflower seeds before dusk.",
        "Hulled seeds keep the patio underneath much tidier.",
    ),
)

_COUNT_METRICS: Tuple[Tuple[str, str, str, str], ...] = (
    ("jogging", "kilometers", "ran", "How many total kilometers did I run across all recorded sessions?"),
    ("cello practice", "hours", "practiced cello for", "How many total hours did I practice cello across all recorded sessions?"),
    ("novel drafting", "pages", "drafted", "How many total pages did I draft across all recorded sessions?"),
    ("lap swimming", "laps", "swam", "How many total laps did I swim across all recorded sessions?"),
    ("volunteer tutoring", "sessions", "led", "How many total tutoring sessions did I lead across all recorded logs?"),
    ("sketchbook drawing", "sketches", "completed", "How many total sketches did I complete across all recorded sessions?"),
)

_SPEAKER_PAIRS: Tuple[Tuple[str, str, str, str, str, str], ...] = (
    (
        "coffee roast",
        "single-origin washed Ethiopian beans",
        "honey-processed Costa Rican beans",
        "My favorite coffee roast is {item}.",
        "my favorite coffee roast is {item}.",
        "Which coffee roast did {who} favor?",
    ),
    (
        "note-taking tool",
        "plain Markdown notebooks",
        "dot-grid fountain-pen journals",
        "My preferred note-taking tool is {item}.",
        "my preferred note-taking tool is {item}.",
        "Which note-taking tool did {who} prefer?",
    ),
    (
        "commute podcast genre",
        "maritime history documentaries",
        "botanical science interviews",
        "I mainly listen to {item} on my commute.",
        "I mainly listen to {item} on my commute.",
        "Which commute podcast genre did {who} listen to?",
    ),
    (
        "weekend bread recipe",
        "rosemary olive-oil focaccia",
        "seeded Nordic rye loaves",
        "I usually bake {item} on weekends.",
        "I usually bake {item} on weekends.",
        "Which weekend bread recipe did {who} bake?",
    ),
    (
        "desk lamp bulb",
        "2700K warm amber LED",
        "4000K neutral daylight LED",
        "I chose a {item} for my desk lamp.",
        "I chose a {item} for my desk lamp.",
        "Which desk lamp bulb did {who} choose?",
    ),
    (
        "camping stove fuel",
        "isobutane canister fuel",
        "denatured alcohol fuel",
        "I rely on {item} for camping trips.",
        "I rely on {item} for camping trips.",
        "Which camping stove fuel did {who} rely on?",
    ),
    (
        "chess opening",
        "Caro-Kann Defense",
        "Queen's Gambit Declined",
        "I have been studying the {item} lately.",
        "I have been studying the {item} lately.",
        "Which chess opening did {who} study?",
    ),
    (
        "indoor herb",
        "lemon thyme",
        "flat-leaf parsley",
        "I picked {item} for the kitchen windowsill.",
        "I picked {item} for the kitchen windowsill.",
        "Which indoor herb did {who} pick for the windowsill?",
    ),
)

_PREFERENCE_SCENARIOS: Tuple[Dict[str, Any], ...] = (
    {
        "topic": "dinner",
        "old_pref": "spicy peanut noodle bowls",
        "new_pref": "nut-free and dairy-free grilled fish dishes",
        "reason": "changing my weeknight cooking routine",
        "question": (
            "Which menu option fits my current dietary needs: creamy walnut pasta, "
            "lemon-herb baked trout with rice, or peanut tofu stir-fry?"
        ),
        "answer_val": "lemon-herb baked trout with rice",
        "chatter": "I am planning the grocery list for Friday's dinner with friends.",
    },
    {
        "topic": "vacation",
        "old_pref": "crowded beach resorts",
        "new_pref": "quiet train-accessible mountain villages without renting a car",
        "reason": "wanting a change of pace this autumn",
        "question": (
            "Which holiday destination matches my current travel preferences: a car-dependent coastal "
            "condo, an alpine valley village on the regional rail line, or a bustling boardwalk hotel?"
        ),
        "answer_val": "an alpine valley village on the regional rail line",
        "chatter": "I set aside five vacation days in late September and started sketching an itinerary.",
    },
    {
        "topic": "keyboard",
        "old_pref": "loud clicky blue mechanical switches",
        "new_pref": "silent tactile low-profile switches under $110",
        "reason": "updating my desk setup this month",
        "question": (
            "Which keyboard should I buy given my current setup constraints: a $160 silent tactile board, "
            "a $85 clicky blue-switch board, or a $95 silent tactile low-profile board?"
        ),
        "answer_val": "a $95 silent tactile low-profile board",
        "chatter": "I reorganized my study desk this morning and cleared space beside the monitor stand.",
    },
    {
        "topic": "workout",
        "old_pref": "high-impact treadmill sprints",
        "new_pref": "low-impact morning workouts under 35 minutes using only a kettlebell or mat",
        "reason": "switching up my morning schedule",
        "question": (
            "Which routine suits my current exercise constraints: a 50-minute box-jump circuit, "
            "a 30-minute kettlebell and mat mobility flow, or a 45-minute uphill sprint session?"
        ),
        "answer_val": "a 30-minute kettlebell and mat mobility flow",
        "chatter": "I laid out my exercise mat near the balcony window before breakfast.",
    },
    {
        "topic": "gardening",
        "old_pref": "full-sun Mediterranean herbs",
        "new_pref": "shade-tolerant perennial ferns that stay safe around house cats",
        "reason": "redesigning the courtyard planters",
        "question": (
            "Which courtyard plant fits my current constraints: sun-loving rosemary, "
            "cat-safe shaded Boston fern, or toxic-to-cats sago palm?"
        ),
        "answer_val": "cat-safe shaded Boston fern",
        "chatter": "I swept the courtyard flagstones and checked the drainage trays under the pots.",
    },
    {
        "topic": "editor",
        "old_pref": "heavy cloud-only browser IDEs",
        "new_pref": "offline-first terminal editors with zero telemetry and low memory usage",
        "reason": "reorganizing my development tooling",
        "question": (
            "Which code editor aligns with my current workflow preference: an offline terminal editor "
            "with zero telemetry, a browser-only cloud workspace, or an always-online collaborative IDE?"
        ),
        "answer_val": "an offline terminal editor with zero telemetry",
        "chatter": "I updated my laptop backup script before packing for next week's train trip.",
    },
    {
        "topic": "camera",
        "old_pref": "heavy full-frame DSLR kits",
        "new_pref": "weather-sealed pocketable cameras weighing under 450 grams",
        "reason": "rethinking what I pack for weekend outings",
        "question": (
            "Which camera fits my current hiking requirements: a 980-gram studio DSLR, "
            "a 390-gram weather-sealed compact camera, or a 320-gram non-weather-sealed vintage body?"
        ),
        "answer_val": "a 390-gram weather-sealed compact camera",
        "chatter": "I cleaned my lens microfiber cloths and checked the spare SD cards.",
    },
    {
        "topic": "tea",
        "old_pref": "high-caffeine black breakfast teas in the evening",
        "new_pref": "caffeine-free roasted barley or chamomile infusions after 4 PM",
        "reason": "changing my evening routine",
        "question": (
            "Which evening drink matches my current preference: double-strength Assam black tea, "
            "roasted barley herbal infusion, or matcha green tea?"
        ),
        "answer_val": "roasted barley herbal infusion",
        "chatter": "I rinsed the ceramic teapot and refilled the kettle after dinner.",
    },
)

_UPDATE_TEMPLATES: Tuple[Dict[str, Any], ...] = (
    {
        "attr": "dentist clinic",
        "question": "Which dentist clinic do I currently go to?",
        "values": (
            "Maple Grove Dental",
            "Riverbend Family Dentistry",
            "Northgate Smile Care",
            "Linden Street Dental",
            "Clearwater Dental Associates",
        ),
        "old_stmt": "I booked my semi-annual cleaning at {v_old}, which has been my regular dentist clinic.",
        "cancel_stmt": "On {d_new}, I permanently ended my patient registration with {v_old}.",
        "new_stmt": "I signed up with {v_new} as my new permanent dentist clinic.",
        "chatter": "I updated my health insurance card folder and saved my calendar reminders.",
    },
    {
        "attr": "cycling club",
        "question": "Which cycling club am I currently a member of?",
        "values": (
            "Valley Wheelers",
            "Harbor Spoke Collective",
            "Timberline Riders",
            "Canal Path Cyclists",
            "Meadowlark Velo Club",
        ),
        "old_stmt": "I renewed my annual pass with {v_old} as my main weekend cycling club.",
        "cancel_stmt": "On {d_new}, I permanently withdrew my membership from {v_old}.",
        "new_stmt": "I joined {v_new} as my new permanent weekend cycling club.",
        "chatter": "I checked the tire pressure on my commuter bike and packed spare tubes.",
    },
    {
        "attr": "weekly pottery class day",
        "question": "Which day of the week is my pottery class currently scheduled on?",
        "values": ("Tuesday", "Wednesday", "Thursday", "Saturday", "Monday"),
        "old_stmt": "My weekly studio pottery class meets every {v_old} evening.",
        "cancel_stmt": "On {d_new}, the studio permanently cancelled my {v_old} pottery class slot.",
        "new_stmt": "I enrolled in the {v_new} evening pottery class as my new permanent slot.",
        "chatter": "I washed my canvas apron and packed my rib tools in the studio tote.",
    },
    {
        "attr": "backup cloud provider",
        "question": "Which backup storage provider do I currently use for my photo archive?",
        "values": (
            "GlacierVault",
            "CedarSync",
            "NorthArchive",
            "BrambleCloud",
            "StoneKeep Storage",
        ),
        "old_stmt": "My encrypted family photo archive is currently backed up to {v_old}.",
        "cancel_stmt": "On {d_new}, I closed my {v_old} account and removed my photo archive from it.",
        "new_stmt": "I now exclusively use {v_new} as my permanent photo archive backup provider.",
        "chatter": "I verified the checksum manifests on last autumn's raw photo folders.",
    },
    {
        "attr": "running shoe model",
        "question": "Which running shoe model do I currently train in?",
        "values": (
            "Strider Glide 4",
            "Crestline Tempo 2",
            "Trailhawk Cushion 5",
            "Windward Pace 3",
            "Cairn Runner 6",
        ),
        "old_stmt": "I have been doing all my weekly road runs in the {v_old} running shoes.",
        "cancel_stmt": "On {d_new}, I permanently retired my worn-out {v_old} running shoes.",
        "new_stmt": "I switched permanently to the {v_new} running shoes for all my weekly runs.",
        "chatter": "I logged my stretching routine and rinsed the mud off my running socks.",
    },
    {
        "attr": "monthly book club venue",
        "question": "Where does my monthly book club currently meet?",
        "values": (
            "Lantern Courtyard Cafe",
            "Old Mill Reading Room",
            "Sycamore Corner Bakery",
            "Harborview Public Library",
            "Copper Kettle Tea House",
        ),
        "old_stmt": "Our monthly neighborhood book club meets at {v_old}.",
        "cancel_stmt": "On {d_new}, our monthly book club permanently stopped meeting at {v_old} due to renovations.",
        "new_stmt": "We permanently relocated our monthly book club meetings to {v_new}.",
        "chatter": "I finished bookmarking the final chapter for next month's group discussion.",
    },
)


@dataclass
class _SessionChunk:
    chunk_id: int
    session_num: int
    date: dt.date
    user_sentences: List[str]
    assistant_reply: str

    def date_str(self) -> str:
        return self.date.isoformat()

    def valid_from_ns(self) -> int:
        epoch = dt.datetime(self.date.year, self.date.month, self.date.day, tzinfo=dt.timezone.utc)
        return int(epoch.timestamp()) * 1_000_000_000

    def dialogue_body(self) -> str:
        user_txt = " ".join(s.strip() for s in self.user_sentences if s.strip())
        return f"user: {user_txt}\nassistant: {self.assistant_reply.strip()}"

    def chunk_text(self) -> str:
        return f"[mem:{self.chunk_id}] Session {self.session_num} ({self.date_str()}):\n{self.dialogue_body()}"

    def mem_result_block(self, score: float) -> str:
        return (
            f'[mem:{self.chunk_id} kind="session" symbol="session_{self.session_num:02d}" '
            f'repo="1" valid_from="{self.valid_from_ns()}" state="active" score="{score:.4f}"]\n'
            f"Session {self.session_num} ({self.date_str()}):\n"
            f"{self.dialogue_body()}\n"
            f"[/mem:{self.chunk_id}]"
        )

    def clone(
        self,
        *,
        new_id: Optional[int] = None,
        new_session_num: Optional[int] = None,
        new_date: Optional[dt.date] = None,
    ) -> "_SessionChunk":
        return _SessionChunk(
            chunk_id=self.chunk_id if new_id is None else new_id,
            session_num=self.session_num if new_session_num is None else new_session_num,
            date=self.date if new_date is None else new_date,
            user_sentences=list(self.user_sentences),
            assistant_reply=self.assistant_reply,
        )


@dataclass
class _DeletionSpec:
    """Exact minimal sentence deletions to convert a `D+` haystack into an unanswerable `D-`."""

    # Map of chunk_id -> exact set of user_sentence indices to delete
    delete_user_indices: Dict[int, Set[int]]
    # Optional replacement assistant replies for chunks whose reply carried the sole fact
    override_assistant: Dict[int, str]
    # Substrings (lowercase) that MUST NOT remain in `D-` doc_txt
    forbidden_after_delete: Tuple[str, ...] = ()

    def remap_ids(self, id_map: Mapping[int, int]) -> "_DeletionSpec":
        return _DeletionSpec(
            delete_user_indices={
                id_map[cid]: set(idxs) for cid, idxs in self.delete_user_indices.items()
            },
            override_assistant={
                id_map[cid]: txt for cid, txt in self.override_assistant.items()
            },
            forbidden_after_delete=self.forbidden_after_delete,
        )


def _finalize_chunk_identities(
    rng: random.Random,
    chunks: Sequence[_SessionChunk],
    required_ids: Sequence[int],
    bridge_ids: Optional[Sequence[int]],
    del_spec: _DeletionSpec,
    *,
    alloc_id: Optional[Callable[[], int]] = None,
    preserve_session_nums: bool = False,
) -> Tuple[List[_SessionChunk], List[int], Optional[List[int]], _DeletionSpec, Dict[int, int]]:
    """Eliminate spurious `session_num` & `chunk_id` rank shortcuts AND 6-digit citation bloat.

    Assigns randomized distinct `session_num`s in `1..=40` (unless `preserve_session_nums=True`
    for an exact slot-reorder twin whose session labels should mirror its parent) AND allocates
    per-row randomized 1-2 digit `chunk_id`s from `1..=max(40, n)` (default) so neither
    `session_num` nor `chunk_id` rank correlates with gold vs distractor membership or chronology,
    and citations stay concise (~4 tokens instead of 6-digit bloat).
    """
    n = len(chunks)
    if alloc_id is not None:
        fresh_ids = [alloc_id() for _ in range(n)]
        rng.shuffle(fresh_ids)
    else:
        pool_hi = max(CHUNK_ID_POOL_MAX, n)
        fresh_ids = rng.sample(range(1, pool_hi + 1), n)
    id_map = {c.chunk_id: fresh_ids[i] for i, c in enumerate(chunks)}
    if preserve_session_nums:
        sess_nums = [c.session_num for c in chunks]
    else:
        sess_nums = rng.sample(range(1, max(40, n) + 1), n)
    new_chunks = [
        c.clone(new_id=id_map[c.chunk_id], new_session_num=sess_nums[i])
        for i, c in enumerate(chunks)
    ]
    new_req = [id_map[cid] for cid in required_ids]
    new_bridge = [id_map[cid] for cid in bridge_ids] if bridge_ids is not None else None
    new_del = del_spec.remap_ids(id_map)
    return new_chunks, new_req, new_bridge, new_del, id_map


def _format_cites(ids: Sequence[int]) -> str:
    return " ".join(f"[mem:{cid}]" for cid in ids)


def _format_doc_txt(chunks: Sequence[_SessionChunk]) -> str:
    n = len(chunks)
    blocks = []
    for idx, ch in enumerate(chunks):
        score = max(0.05, 0.92 - 0.06 * idx)
        blocks.append(ch.mem_result_block(score=score))
    return f'<mem_result op="query" mode="hybrid" count="{n}">\n' + "\n".join(blocks) + "\n</mem_result>"


def _normalize_question(text: str) -> str:
    s = _NORM_Q_RE.sub(" ", str(text or "").lower())
    return " ".join(s.split())


def _extract_eval_question_hashes(paths: Sequence[Path]) -> Set[str]:
    hashes: Set[str] = set()
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Eval exclusion path does not exist: {p}")
        raw_txt = p.read_text(encoding="utf-8").strip()
        if not raw_txt:
            continue
        items: List[Any]
        if p.suffix.lower() == ".json":
            loaded = json.loads(raw_txt)
            items = loaded if isinstance(loaded, list) else [loaded]
        else:
            items = [json.loads(line) for line in raw_txt.splitlines() if line.strip()]
        for obj in items:
            if not isinstance(obj, Mapping):
                continue
            for key in ("question", "query", "query_text", "prompt"):
                val = obj.get(key)
                if isinstance(val, str) and val.strip():
                    norm = _normalize_question(val)
                    if norm:
                        hashes.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())
            msgs = obj.get("messages")
            if isinstance(msgs, list):
                for m in msgs:
                    if isinstance(m, Mapping) and m.get("role") == "user":
                        norm = _normalize_question(str(m.get("content") or ""))
                        if norm:
                            hashes.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())
    return hashes


def _build_row(
    *,
    row_id: str,
    family: str,
    subkind: str,
    query: str,
    chunks: Sequence[_SessionChunk],
    answer: str,
    is_abstain: bool,
    required_chunk_ids: Sequence[int],
    bridge_chunk_ids: Optional[Sequence[int]] = None,
    twin_pair_id: Optional[str] = None,
    twin_role: str = "standalone",
    minimal_pair_id: Optional[str] = None,
    minimal_pair_role: Optional[str] = None,
    audit_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    doc_txt = _format_doc_txt(chunks)
    req_ids = [int(x) for x in required_chunk_ids]
    if is_abstain:
        if req_ids:
            raise ValueError(f"Abstention row {row_id} must have empty required_chunk_ids")
        bridge_ids: List[str] = []
    else:
        present_ids = {c.chunk_id for c in chunks}
        for rid in req_ids:
            if rid not in present_ids:
                raise ValueError(f"Row {row_id} required_chunk_id {rid} missing from chunks {sorted(present_ids)}")
        all_bridge = list(req_ids)
        if bridge_chunk_ids:
            for bid in bridge_chunk_ids:
                if int(bid) in present_ids and int(bid) not in all_bridge:
                    all_bridge.append(int(bid))
        bridge_ids = [str(x) for x in all_bridge]

    messages = [
        {"role": "user", "content": query},
        {
            "role": "assistant",
            "content": f'<mem_query mode="hybrid" limit="{len(chunks)}">{query}</mem_query>\n{doc_txt}\n{answer}',
        },
    ]
    row: Dict[str, Any] = {
        "id": row_id,
        "domain": DOMAIN_NAME,
        "source": f"synthetic_tms:{family}:{subkind}",
        "family": family,
        "subkind": subkind,
        "twin_pair_id": twin_pair_id,
        "twin_role": twin_role,
        "minimal_pair_id": minimal_pair_id,
        "minimal_pair_role": minimal_pair_role,
        "query": query,
        "question": query,
        "chunks": [c.chunk_text() for c in chunks],
        "doc_txt": doc_txt,
        "answer": answer,
        "is_abstain": bool(is_abstain),
        "abstain": bool(is_abstain),
        "required_chunk_ids": req_ids,
        "bridge_doc_ids": bridge_ids,
        "messages": messages,
    }
    if audit_meta:
        row["audit"] = dict(audit_meta)
    return row


def _make_distractor_chunks(
    rng: random.Random,
    *,
    count: int,
    start_temp_id: int,
    base_date: dt.date,
    avoid_dates: Set[dt.date],
) -> List[_SessionChunk]:
    picked = rng.sample(list(_DISTRACTOR_SNIPPETS), min(count, len(_DISTRACTOR_SNIPPETS)))
    out: List[_SessionChunk] = []
    for i, (u_line, a_line) in enumerate(picked):
        d = base_date + dt.timedelta(days=rng.randint(-45, 90))
        while d in avoid_dates:
            d += dt.timedelta(days=1)
        avoid_dates.add(d)
        out.append(
            _SessionChunk(
                chunk_id=start_temp_id + i,
                session_num=1,
                date=d,
                user_sentences=[u_line],
                assistant_reply=a_line,
            )
        )
    return out


def _apply_minimal_deletion(
    chunks: Sequence[_SessionChunk],
    spec: _DeletionSpec,
) -> List[_SessionChunk]:
    out: List[_SessionChunk] = []
    for ch in chunks:
        del_idxs = spec.delete_user_indices.get(ch.chunk_id, set())
        kept_sents = [s for idx, s in enumerate(ch.user_sentences) if idx not in del_idxs]
        if not kept_sents:
            raise RuntimeError(
                f"Minimal deletion removed every user sentence in chunk {ch.chunk_id}; "
                "each target chunk must retain topical chatter so D- stays lexically matched to D+."
            )
        new_reply = spec.override_assistant.get(ch.chunk_id, ch.assistant_reply)
        out.append(
            _SessionChunk(
                chunk_id=ch.chunk_id,
                session_num=ch.session_num,
                date=ch.date,
                user_sentences=kept_sents,
                assistant_reply=new_reply,
            )
        )
    return out


def _build_temporal_items(
    rng: random.Random,
    n_target: int,
    chunks_per_row: int,
) -> List[Tuple[Dict[str, Any], List[_SessionChunk], _DeletionSpec]]:
    """Generate `n_target` Temporal Reasoning rows including T0 slot-reorder & T1 date-swap twins."""
    items: List[Tuple[Dict[str, Any], List[_SessionChunk], _DeletionSpec]] = []
    pair_idx = 0
    mode_counts = [0, 0, 0, 0]
    base_epoch = dt.date(2024, 1, 10)

    while len(items) < n_target:
        mode = pair_idx % 4
        sub_idx = mode_counts[mode]
        mode_counts[mode] += 1
        pair_id = f"tms_temp_pair_{pair_idx:04d}"
        pair_idx += 1
        anchor_date = base_epoch + dt.timedelta(days=rng.randint(0, 620))

        if mode == 0:
            # Date difference (days or exact weeks) + slot_reorder_t0 twin
            (ev_a, ger_a, loc_a), (ev_b, ger_b, loc_b) = rng.sample(list(_EVENTS), 2)
            use_weeks = (sub_idx % 3 == 0)
            delta_days = rng.randint(2, 14) * 7 if use_weeks else rng.randint(4, 75)
            d_a = anchor_date
            d_b = anchor_date + dt.timedelta(days=delta_days)
            if sub_idx % 2 == 1:
                d_a, d_b = d_b, d_a
            ch_a = _SessionChunk(
                chunk_id=1,
                session_num=1,
                date=d_a,
                user_sentences=[
                    f"Busy day around {loc_a} this afternoon.",
                    f"Today on {d_a.isoformat()}, I {ev_a}.",
                ],
                assistant_reply="Good to log that milestone on your calendar.",
            )
            ch_b = _SessionChunk(
                chunk_id=2,
                session_num=2,
                date=d_b,
                user_sentences=[
                    f"Spent the morning near {loc_b} wrapping up errands.",
                    f"Today on {d_b.isoformat()}, I {ev_b}.",
                ],
                assistant_reply="Sounds like a productive morning.",
            )
            avoid = {d_a, d_b}
            dists = _make_distractor_chunks(
                rng, count=chunks_per_row - 2, start_temp_id=10, base_date=anchor_date, avoid_dates=avoid
            )
            raw_base = [ch_a, ch_b] + dists
            rng.shuffle(raw_base)
            raw_del = _DeletionSpec(
                delete_user_indices={2: {1}},
                override_assistant={},
                forbidden_after_delete=(ev_b.lower(),),
            )
            chunks_base, req_base, _, del_spec_base, _ = _finalize_chunk_identities(
                rng, raw_base, [1, 2], None, raw_del
            )
            if use_weeks:
                q = f"How many weeks passed between {ger_a} and {ger_b}?"
                val_txt = f"{delta_days // 7} weeks"
                sub = "date_diff_weeks"
            else:
                q = f"How many days passed between {ger_a} and {ger_b}?"
                val_txt = f"{delta_days} days"
                sub = "date_diff_days"
            row_base = _build_row(
                row_id=f"syn_tms_temp_{len(items):05d}",
                family="temporal_reasoning",
                subkind=sub,
                query=q,
                chunks=chunks_base,
                answer=f"{_format_cites(req_base)} {val_txt}",
                is_abstain=False,
                required_chunk_ids=req_base,
                twin_pair_id=pair_id,
                twin_role="base",
                audit_meta={"date_a": d_a.isoformat(), "date_b": d_b.isoformat(), "delta_days": delta_days},
            )
            items.append((row_base, chunks_base, del_spec_base))

            # Meaning-preserving T0 twin: reverse slot order with fresh shuffled chunk IDs
            if len(items) < n_target:
                rev_chunks = list(reversed(chunks_base))
                chunks_t0, req_t0, _, del_spec_t0, _ = _finalize_chunk_identities(
                    rng,
                    rev_chunks,
                    req_base,
                    None,
                    del_spec_base,
                    preserve_session_nums=True,
                )
                row_t0 = _build_row(
                    row_id=f"syn_tms_temp_{len(items):05d}",
                    family="temporal_reasoning",
                    subkind=f"{sub}_slot_reorder",
                    query=q,
                    chunks=chunks_t0,
                    answer=f"{_format_cites(req_t0)} {val_txt}",
                    is_abstain=False,
                    required_chunk_ids=req_t0,
                    twin_pair_id=pair_id,
                    twin_role="slot_reorder_t0",
                    audit_meta={"date_a": d_a.isoformat(), "date_b": d_b.isoformat(), "delta_days": delta_days},
                )
                items.append((row_t0, chunks_t0, del_spec_t0))

        elif mode == 1:
            # Before/after & which-happened-first + meaning-flipping T1 date-swap twin!
            (ev_a, ger_a, loc_a), (ev_b, ger_b, loc_b) = rng.sample(list(_EVENTS), 2)
            gap = rng.randint(3, 60)
            d_early = anchor_date
            d_late = anchor_date + dt.timedelta(days=gap)
            a_is_first = (sub_idx % 2 == 0)
            d_a, d_b = (d_early, d_late) if a_is_first else (d_late, d_early)
            ch_a = _SessionChunk(
                chunk_id=1,
                session_num=1,
                date=d_a,
                user_sentences=[
                    f"Stopped by {loc_a} earlier today.",
                    f"I {ev_a} on {d_a.isoformat()}.",
                ],
                assistant_reply="Noted that event in your session log.",
            )
            ch_b = _SessionChunk(
                chunk_id=2,
                session_num=2,
                date=d_b,
                user_sentences=[
                    f"Checked in around {loc_b} this evening.",
                    f"I {ev_b} on {d_b.isoformat()}.",
                ],
                assistant_reply="Logged for later reference.",
            )
            avoid = {d_a, d_b}
            dists = _make_distractor_chunks(
                rng, count=chunks_per_row - 2, start_temp_id=10, base_date=anchor_date, avoid_dates=avoid
            )
            raw_base = [ch_b, dists[0], ch_a] + dists[1:]
            rng.shuffle(raw_base)
            raw_del = _DeletionSpec(
                delete_user_indices={1: {1}},
                override_assistant={},
                forbidden_after_delete=(ev_a.lower(),),
            )
            chunks_base, req_base, _, del_spec_base, id_map_base = _finalize_chunk_identities(
                rng, raw_base, [1, 2], None, raw_del
            )
            cid_a, cid_b = id_map_base[1], id_map_base[2]
            ask_before_after = ((sub_idx // 2) % 2 == 0)
            if ask_before_after:
                q = f"Did {ger_a} happen before or after {ger_b}?"
                ans_val = "before" if d_a < d_b else "after"
                ans_val_flip = "after" if d_a < d_b else "before"
                sub = "before_after"
            else:
                q = f"Which happened first: {ger_a} or {ger_b}?"
                ans_val = ger_a if d_a < d_b else ger_b
                ans_val_flip = ger_b if d_a < d_b else ger_a
                sub = "which_first"
            row_base = _build_row(
                row_id=f"syn_tms_temp_{len(items):05d}",
                family="temporal_reasoning",
                subkind=sub,
                query=q,
                chunks=chunks_base,
                answer=f"{_format_cites(req_base)} {ans_val}",
                is_abstain=False,
                required_chunk_ids=req_base,
                twin_pair_id=pair_id,
                twin_role="base",
                audit_meta={"date_a": d_a.isoformat(), "date_b": d_b.isoformat(), "ans": ans_val},
            )
            items.append((row_base, chunks_base, del_spec_base))

            # Meaning-flipping T1 twin: IDENTICAL slot positions, SWAPPED dates -> FLIPS answer!
            if len(items) < n_target:
                swapped_raw: List[_SessionChunk] = []
                for c in chunks_base:
                    if c.chunk_id == cid_a:
                        swapped_raw.append(
                            _SessionChunk(
                                chunk_id=c.chunk_id,
                                session_num=c.session_num,
                                date=d_b,
                                user_sentences=[
                                    f"Stopped by {loc_a} earlier today.",
                                    f"I {ev_a} on {d_b.isoformat()}.",
                                ],
                                assistant_reply=c.assistant_reply,
                            )
                        )
                    elif c.chunk_id == cid_b:
                        swapped_raw.append(
                            _SessionChunk(
                                chunk_id=c.chunk_id,
                                session_num=c.session_num,
                                date=d_a,
                                user_sentences=[
                                    f"Checked in around {loc_b} this evening.",
                                    f"I {ev_b} on {d_a.isoformat()}.",
                                ],
                                assistant_reply=c.assistant_reply,
                            )
                        )
                    else:
                        swapped_raw.append(c.clone())
                chunks_t1, req_t1, _, del_spec_t1, _ = _finalize_chunk_identities(
                    rng,
                    swapped_raw,
                    req_base,
                    None,
                    del_spec_base,
                    preserve_session_nums=True,
                )
                row_t1 = _build_row(
                    row_id=f"syn_tms_temp_{len(items):05d}",
                    family="temporal_reasoning",
                    subkind=f"{sub}_date_swap",
                    query=q,
                    chunks=chunks_t1,
                    answer=f"{_format_cites(req_t1)} {ans_val_flip}",
                    is_abstain=False,
                    required_chunk_ids=req_t1,
                    twin_pair_id=pair_id,
                    twin_role="date_swap_t1",
                    audit_meta={"date_a": d_b.isoformat(), "date_b": d_a.isoformat(), "ans": ans_val_flip},
                )
                items.append((row_t1, chunks_t1, del_spec_t1))

        elif mode == 2:
            # 3-event chronological earliest / most-recent out-of-order
            picked_evs = rng.sample(list(_EVENTS), 3)
            offsets = sorted(rng.sample(range(5, 110), 3))
            ev_dates = [anchor_date + dt.timedelta(days=o) for o in offsets]
            ev_chunks: List[_SessionChunk] = []
            for idx_e, ((ev, _ger, loc), d_ev) in enumerate(zip(picked_evs, ev_dates), start=1):
                ev_chunks.append(
                    _SessionChunk(
                        chunk_id=idx_e,
                        session_num=idx_e,
                        date=d_ev,
                        user_sentences=[
                            f"Wrapped up my errands near {loc} this afternoon.",
                            f"On {d_ev.isoformat()}, I {ev}.",
                        ],
                        assistant_reply="Recorded that date cleanly.",
                    )
                )
            avoid = set(ev_dates)
            dists = _make_distractor_chunks(
                rng, count=chunks_per_row - 3, start_temp_id=10, base_date=anchor_date, avoid_dates=avoid
            )
            ask_latest = (sub_idx % 2 == 0)
            target_idx = 2 if ask_latest else 0
            target_tmp_id = ev_chunks[target_idx].chunk_id
            target_ger = picked_evs[target_idx][1]
            all_tmp_ids = [c.chunk_id for c in ev_chunks]
            raw_base = [ev_chunks[1], dists[0], ev_chunks[2], ev_chunks[0]] + dists[1:]
            rng.shuffle(raw_base)
            raw_del = _DeletionSpec(
                delete_user_indices={target_tmp_id: {1}},
                override_assistant={},
                forbidden_after_delete=(picked_evs[target_idx][0].lower(),),
            )
            chunks_base, req_base, bridge_base, del_spec_base, _ = _finalize_chunk_identities(
                rng, raw_base, [target_tmp_id], all_tmp_ids, raw_del
            )
            ger_list = [e[1] for e in picked_evs]
            rng.shuffle(ger_list)
            if ask_latest:
                q = f"Which of these happened most recently: {ger_list[0]}, {ger_list[1]}, or {ger_list[2]}?"
                sub = "chronological_most_recent"
            else:
                q = f"Which of these happened earliest: {ger_list[0]}, {ger_list[1]}, or {ger_list[2]}?"
                sub = "chronological_earliest"
            row_base = _build_row(
                row_id=f"syn_tms_temp_{len(items):05d}",
                family="temporal_reasoning",
                subkind=sub,
                query=q,
                chunks=chunks_base,
                answer=f"{_format_cites(req_base)} {target_ger}",
                is_abstain=False,
                required_chunk_ids=req_base,
                bridge_chunk_ids=bridge_base,
                twin_pair_id=pair_id,
                twin_role="base",
                audit_meta={"target_date": ev_dates[target_idx].isoformat(), "ask_latest": ask_latest},
            )
            items.append((row_base, chunks_base, del_spec_base))

        else:
            # `[Current date: YYYY-MM-DD] How many days have passed since ...?` + T1 date-shift twin!
            ev, ger, loc = rng.choice(_EVENTS)
            delta_1 = rng.randint(5, 65)
            delta_2 = delta_1 + rng.randint(6, 25)
            cur_date = anchor_date + dt.timedelta(days=delta_2 + 5)
            ev_date_1 = cur_date - dt.timedelta(days=delta_1)
            ev_date_2 = cur_date - dt.timedelta(days=delta_2)
            ch_1 = _SessionChunk(
                chunk_id=1,
                session_num=1,
                date=ev_date_1,
                user_sentences=[
                    f"Quick update after visiting {loc}.",
                    f"I {ev} earlier today ({ev_date_1.isoformat()}).",
                ],
                assistant_reply="Great, I will keep that timestamp handy.",
            )
            avoid = {ev_date_1, ev_date_2, cur_date}
            dists = _make_distractor_chunks(
                rng, count=chunks_per_row - 1, start_temp_id=10, base_date=ev_date_1, avoid_dates=avoid
            )
            raw_base = [ch_1] + dists
            rng.shuffle(raw_base)
            raw_del = _DeletionSpec(
                delete_user_indices={1: {1}},
                override_assistant={},
                forbidden_after_delete=(ev.lower(),),
            )
            chunks_base, req_base, _, del_spec_base, id_map_base = _finalize_chunk_identities(
                rng, raw_base, [1], None, raw_del
            )
            cid_1 = id_map_base[1]
            q = f"[Current date: {cur_date.isoformat()}] How many days have passed since {ger}?"
            row_base = _build_row(
                row_id=f"syn_tms_temp_{len(items):05d}",
                family="temporal_reasoning",
                subkind="days_ago_current_date",
                query=q,
                chunks=chunks_base,
                answer=f"{_format_cites(req_base)} {delta_1} days",
                is_abstain=False,
                required_chunk_ids=req_base,
                twin_pair_id=pair_id,
                twin_role="base",
                audit_meta={"cur_date": cur_date.isoformat(), "ev_date": ev_date_1.isoformat(), "delta": delta_1},
            )
            items.append((row_base, chunks_base, del_spec_base))

            if len(items) < n_target:
                shifted_raw = [
                    _SessionChunk(
                        chunk_id=c.chunk_id,
                        session_num=c.session_num,
                        date=ev_date_2,
                        user_sentences=[
                            f"Quick update after visiting {loc}.",
                            f"I {ev} earlier today ({ev_date_2.isoformat()}).",
                        ],
                        assistant_reply=c.assistant_reply,
                    )
                    if c.chunk_id == cid_1
                    else c.clone()
                    for c in chunks_base
                ]
                chunks_t1, req_t1, _, del_spec_t1, _ = _finalize_chunk_identities(
                    rng,
                    shifted_raw,
                    req_base,
                    None,
                    del_spec_base,
                    preserve_session_nums=True,
                )
                row_t1 = _build_row(
                    row_id=f"syn_tms_temp_{len(items):05d}",
                    family="temporal_reasoning",
                    subkind="days_ago_date_shift",
                    query=q,
                    chunks=chunks_t1,
                    answer=f"{_format_cites(req_t1)} {delta_2} days",
                    is_abstain=False,
                    required_chunk_ids=req_t1,
                    twin_pair_id=pair_id,
                    twin_role="date_swap_t1",
                    audit_meta={"cur_date": cur_date.isoformat(), "ev_date": ev_date_2.isoformat(), "delta": delta_2},
                )
                items.append((row_t1, chunks_t1, del_spec_t1))

    return items[:n_target]


def _drop_one_pure_distractor(
    chunks: Sequence[_SessionChunk],
    protected_ids: Set[int],
) -> List[_SessionChunk]:
    """Drop exactly one distractor chunk (not in `protected_ids`) so T0/T1 twins keep exact `chunks_per_row`."""
    dropped = False
    out: List[_SessionChunk] = []
    for ch in chunks:
        if not dropped and ch.chunk_id not in protected_ids:
            dropped = True
            continue
        out.append(ch.clone())
    if not dropped:
        raise RuntimeError(f"No pure distractor available to swap out (len={len(chunks)}, protected={len(protected_ids)})")
    return out


def _build_counting_items(
    rng: random.Random,
    n_target: int,
    chunks_per_row: int,
) -> List[Tuple[Dict[str, Any], List[_SessionChunk], _DeletionSpec]]:
    """Generate `n_target` Multi-Session Counting & Aggregation rows with T0 dup / T1 add twins."""
    items: List[Tuple[Dict[str, Any], List[_SessionChunk], _DeletionSpec]] = []
    pair_idx = 0
    mode_counts = [0, 0, 0]
    base_epoch = dt.date(2024, 2, 1)

    pools = [
        ("workshops", "weekend workshops", "weekend workshop", "attended", _WORKSHOPS),
        ("trails", "hiking trails", "hiking trail", "hiked", _TRAILS),
        ("books", "novels", "novel", "finished reading", _BOOKS),
        ("towns", "regional towns", "regional town", "visited", _TOWNS),
    ]

    while len(items) < n_target:
        mode = pair_idx % 3
        sub_idx = mode_counts[mode]
        mode_counts[mode] += 1
        pair_id = f"tms_cnt_pair_{pair_idx:04d}"
        pair_idx += 1
        anchor_date = base_epoch + dt.timedelta(days=rng.randint(0, 600))

        if mode == 0:
            # Distinct count across 3-4 sessions + dup_mention_t0 (same count) + distinct_add_t1 (+1 count)!
            label, plural_desc, singular_desc, verb, pool = pools[sub_idx % len(pools)]
            n_base = rng.choice([3, 4])
            chosen = rng.sample(list(pool), n_base + 1)
            base_items = chosen[:n_base]
            extra_item = chosen[n_base]
            dates = [anchor_date + dt.timedelta(days=i * rng.randint(6, 15)) for i in range(n_base + 1)]
            base_chunks_tmp: List[_SessionChunk] = []
            for i, itm in enumerate(base_items):
                base_chunks_tmp.append(
                    _SessionChunk(
                        chunk_id=i + 1,
                        session_num=i + 1,
                        date=dates[i],
                        user_sentences=[
                            f"I {verb} a {singular_desc} on {dates[i].isoformat()} with a friend.",
                            f"The specific {singular_desc} was {itm}.",
                        ],
                        assistant_reply="Glad to hear you enjoyed that activity.",
                    )
                )
            avoid = set(dates)
            dists = _make_distractor_chunks(
                rng, count=chunks_per_row - n_base, start_temp_id=20, base_date=anchor_date, avoid_dates=avoid
            )
            raw_base = list(base_chunks_tmp) + dists
            rng.shuffle(raw_base)
            req_tmp = [c.chunk_id for c in base_chunks_tmp]
            raw_del = _DeletionSpec(
                delete_user_indices={base_chunks_tmp[-1].chunk_id: {1}},
                override_assistant={},
                forbidden_after_delete=(base_items[-1].lower(),),
            )
            chunks_base, req_base, _, del_spec_base, _ = _finalize_chunk_identities(
                rng, raw_base, req_tmp, None, raw_del
            )
            q = f"How many distinct {plural_desc} have I {verb}?"
            row_base = _build_row(
                row_id=f"syn_tms_cnt_{len(items):05d}",
                family="multi_session_counting",
                subkind=f"distinct_count_{label}",
                query=q,
                chunks=chunks_base,
                answer=f"{_format_cites(req_base)} {n_base}",
                is_abstain=False,
                required_chunk_ids=req_base,
                twin_pair_id=pair_id,
                twin_role="base",
                audit_meta={"count": n_base, "items": list(base_items)},
            )
            items.append((row_base, chunks_base, del_spec_base))

            # T0 duplicate re-mention twin: replaces 1 distractor with duplicate mention -> SAME count & SAME chunk count!
            if len(items) < n_target:
                dup_tmp_id = 99
                dup_chunk = _SessionChunk(
                    chunk_id=dup_tmp_id,
                    session_num=1,
                    date=dates[n_base],
                    user_sentences=[
                        f"Looking back at my notes on {dates[n_base].isoformat()}.",
                        f"I was still thinking about {base_items[0]}, which I already {verb} earlier.",
                    ],
                    assistant_reply="It sounds like that earlier session really stood out.",
                )
                raw_t0 = _drop_one_pure_distractor(chunks_base, set(req_base)) + [dup_chunk]
                rng.shuffle(raw_t0)
                chunks_t0, req_t0, bridge_t0, del_spec_t0, _ = _finalize_chunk_identities(
                    rng,
                    raw_t0,
                    req_base,
                    list(req_base) + [dup_tmp_id],
                    del_spec_base,
                )
                row_t0 = _build_row(
                    row_id=f"syn_tms_cnt_{len(items):05d}",
                    family="multi_session_counting",
                    subkind=f"dedup_mention_{label}",
                    query=q,
                    chunks=chunks_t0,
                    answer=f"{_format_cites(req_t0)} {n_base}",
                    is_abstain=False,
                    required_chunk_ids=req_t0,
                    bridge_chunk_ids=bridge_t0,
                    twin_pair_id=pair_id,
                    twin_role="dup_mention_t0",
                    audit_meta={"count": n_base, "duplicate_item": base_items[0]},
                )
                items.append((row_t0, chunks_t0, del_spec_t0))

            # T1 distinct addition twin: replaces 1 distractor with NEW extra_item -> count = n_base + 1, SAME chunk count!
            if len(items) < n_target:
                add_tmp_id = 100
                add_chunk = _SessionChunk(
                    chunk_id=add_tmp_id,
                    session_num=1,
                    date=dates[n_base],
                    user_sentences=[
                        f"I {verb} a {singular_desc} on {dates[n_base].isoformat()}.",
                        f"That {singular_desc} was {extra_item}, which was new for me.",
                    ],
                    assistant_reply="Glad to hear you enjoyed that activity.",
                )
                raw_t1 = _drop_one_pure_distractor(chunks_base, set(req_base)) + [add_chunk]
                rng.shuffle(raw_t1)
                raw_del_t1 = _DeletionSpec(
                    delete_user_indices={add_tmp_id: {1}},
                    override_assistant={},
                    forbidden_after_delete=(extra_item.lower(), "new for me", "new addition"),
                )
                chunks_t1, req_t1, _, del_spec_t1, _ = _finalize_chunk_identities(
                    rng,
                    raw_t1,
                    list(req_base) + [add_tmp_id],
                    None,
                    raw_del_t1,
                )
                row_t1 = _build_row(
                    row_id=f"syn_tms_cnt_{len(items):05d}",
                    family="multi_session_counting",
                    subkind=f"distinct_add_{label}",
                    query=q,
                    chunks=chunks_t1,
                    answer=f"{_format_cites(req_t1)} {n_base + 1}",
                    is_abstain=False,
                    required_chunk_ids=req_t1,
                    twin_pair_id=pair_id,
                    twin_role="distinct_add_t1",
                    audit_meta={"count": n_base + 1, "added_item": extra_item},
                )
                items.append((row_t1, chunks_t1, del_spec_t1))

        elif mode == 1:
            # Multi-session integer sum aggregation across 3-5 sessions (cycles ALL 6 metrics!)
            activity, unit, verb_phrase, q = _COUNT_METRICS[sub_idx % len(_COUNT_METRICS)]
            n_sess = rng.choice([3, 4, 5])
            vals = [rng.randint(3, 19) for _ in range(n_sess)]
            total = sum(vals)
            dates = [anchor_date + dt.timedelta(days=i * rng.randint(4, 12)) for i in range(n_sess)]
            sum_chunks_tmp: List[_SessionChunk] = []
            for i, val in enumerate(vals):
                sum_chunks_tmp.append(
                    _SessionChunk(
                        chunk_id=i + 1,
                        session_num=i + 1,
                        date=dates[i],
                        user_sentences=[
                            f"Completed a {activity} session on {dates[i].isoformat()}.",
                            f"I {verb_phrase} {val} {unit} in that session.",
                        ],
                        assistant_reply="Nice consistency keeping track of each session.",
                    )
                )
            avoid = set(dates)
            dists = _make_distractor_chunks(
                rng, count=chunks_per_row - n_sess, start_temp_id=20, base_date=anchor_date, avoid_dates=avoid
            )
            raw_all = list(sum_chunks_tmp) + dists
            rng.shuffle(raw_all)
            req_tmp = [c.chunk_id for c in sum_chunks_tmp]
            raw_del = _DeletionSpec(
                delete_user_indices={sum_chunks_tmp[-1].chunk_id: {1}},
                override_assistant={},
                forbidden_after_delete=(f"{total} {unit}".lower(),),
            )
            chunks_all, req_ids, _, del_spec, _ = _finalize_chunk_identities(
                rng, raw_all, req_tmp, None, raw_del
            )
            row = _build_row(
                row_id=f"syn_tms_cnt_{len(items):05d}",
                family="multi_session_counting",
                subkind="numeric_sum_aggregation",
                query=q,
                chunks=chunks_all,
                answer=f"{_format_cites(req_ids)} {total} {unit}",
                is_abstain=False,
                required_chunk_ids=req_ids,
                twin_pair_id=pair_id,
                twin_role="standalone",
                audit_meta={"activity": activity, "values": vals, "total": total, "unit": unit},
            )
            items.append((row, chunks_all, del_spec))

        else:
            # Multi-session list aggregation citing all 3 contributing sessions concisely
            label, plural_desc, singular_desc, verb, pool = pools[sub_idx % len(pools)]
            picked = rng.sample(list(pool), 3)
            dates = [anchor_date + dt.timedelta(days=i * rng.randint(5, 16)) for i in range(3)]
            list_chunks_tmp: List[_SessionChunk] = []
            for i, itm in enumerate(picked):
                list_chunks_tmp.append(
                    _SessionChunk(
                        chunk_id=i + 1,
                        session_num=i + 1,
                        date=dates[i],
                        user_sentences=[
                            f"I {verb} a {singular_desc} on {dates[i].isoformat()} during my trip.",
                            f"The {singular_desc} was {itm}.",
                        ],
                        assistant_reply="That sounds memorable.",
                    )
                )
            avoid = set(dates)
            dists = _make_distractor_chunks(
                rng, count=chunks_per_row - 3, start_temp_id=20, base_date=anchor_date, avoid_dates=avoid
            )
            raw_all = list(list_chunks_tmp) + dists
            rng.shuffle(raw_all)
            req_tmp = [c.chunk_id for c in list_chunks_tmp]
            raw_del = _DeletionSpec(
                delete_user_indices={list_chunks_tmp[-1].chunk_id: {1}},
                override_assistant={},
                forbidden_after_delete=(picked[-1].lower(),),
            )
            chunks_all, req_ids, _, del_spec, _ = _finalize_chunk_identities(
                rng, raw_all, req_tmp, None, raw_del
            )
            q = f"Which {plural_desc} have I {verb} across my saved sessions?"
            ans = f"{_format_cites(req_ids)} {picked[0]}, {picked[1]}, and {picked[2]}"
            row = _build_row(
                row_id=f"syn_tms_cnt_{len(items):05d}",
                family="multi_session_counting",
                subkind=f"multi_session_list_{label}",
                query=q,
                chunks=chunks_all,
                answer=ans,
                is_abstain=False,
                required_chunk_ids=req_ids,
                twin_pair_id=pair_id,
                twin_role="standalone",
                audit_meta={"items": list(picked)},
            )
            items.append((row, chunks_all, del_spec))

    return items[:n_target]


def _build_speaker_pref_items(
    rng: random.Random,
    n_target: int,
    chunks_per_row: int,
) -> List[Tuple[Dict[str, Any], List[_SessionChunk], _DeletionSpec]]:
    """Generate `n_target` Speaker Attribution (with flip twins) & Preference Evolution rows."""
    items: List[Tuple[Dict[str, Any], List[_SessionChunk], _DeletionSpec]] = []
    pair_idx = 0
    mode_counts = [0, 0]
    base_epoch = dt.date(2024, 3, 1)

    while len(items) < n_target:
        mode = pair_idx % 2
        sub_idx = mode_counts[mode]
        mode_counts[mode] += 1
        pair_id = f"tms_spk_pair_{pair_idx:04d}"
        pair_idx += 1
        anchor_date = base_epoch + dt.timedelta(days=rng.randint(0, 580))

        if mode == 0:
            # Speaker attribution + meaning-flipping T1 speaker-swap twin!
            # Cycle ALL 8 topics across BOTH user & assistant questions (`#900` P1-2).
            topic, item_a, item_b, user_stmt, asst_stmt, q_tmpl = _SPEAKER_PAIRS[
                sub_idx % len(_SPEAKER_PAIRS)
            ]
            ask_user = ((sub_idx // len(_SPEAKER_PAIRS) + sub_idx) % 2 == 0)
            q = q_tmpl.format(who="I" if ask_user else "the assistant")
            ch_base = _SessionChunk(
                chunk_id=1,
                session_num=1,
                date=anchor_date,
                user_sentences=[
                    f"We were comparing notes about {topic} options today.",
                    user_stmt.format(item=item_a),
                ],
                assistant_reply=f"Got it; for my part, {asst_stmt.format(item=item_b)}",
            )
            avoid = {anchor_date}
            dists = _make_distractor_chunks(
                rng, count=chunks_per_row - 1, start_temp_id=10, base_date=anchor_date, avoid_dates=avoid
            )
            raw_base = [ch_base] + dists
            rng.shuffle(raw_base)
            raw_del = (
                _DeletionSpec(
                    delete_user_indices={1: {1}},
                    override_assistant={},
                    forbidden_after_delete=(item_a.lower(),),
                )
                if ask_user
                else _DeletionSpec(
                    delete_user_indices={},
                    override_assistant={1: "Got it, thanks for sharing."},
                    forbidden_after_delete=(item_b.lower(),),
                )
            )
            chunks_base, req_base, _, del_spec_base, id_map_base = _finalize_chunk_identities(
                rng, raw_base, [1], None, raw_del
            )
            cid = id_map_base[1]
            ans_base = item_a if ask_user else item_b
            ans_flip = item_b if ask_user else item_a
            row_base = _build_row(
                row_id=f"syn_tms_spk_{len(items):05d}",
                family="speaker_preference",
                subkind="speaker_attribution",
                query=q,
                chunks=chunks_base,
                answer=f"{_format_cites(req_base)} {ans_base}",
                is_abstain=False,
                required_chunk_ids=req_base,
                twin_pair_id=pair_id,
                twin_role="base",
                audit_meta={
                    "topic": topic,
                    "ask_user": ask_user,
                    "user_item": item_a,
                    "assistant_item": item_b,
                },
            )
            items.append((row_base, chunks_base, del_spec_base))

            # T1 speaker-flip twin: swap user item_a <-> assistant item_b in identical slot!
            if len(items) < n_target:
                flipped_raw = [
                    _SessionChunk(
                        chunk_id=c.chunk_id,
                        session_num=c.session_num,
                        date=c.date,
                        user_sentences=[
                            f"We were comparing notes about {topic} options today.",
                            user_stmt.format(item=item_b),
                        ],
                        assistant_reply=f"Got it; for my part, {asst_stmt.format(item=item_a)}",
                    )
                    if c.chunk_id == cid
                    else c.clone()
                    for c in chunks_base
                ]
                raw_del_t1 = (
                    _DeletionSpec(
                        delete_user_indices={cid: {1}},
                        override_assistant={},
                        forbidden_after_delete=(item_b.lower(),),
                    )
                    if ask_user
                    else _DeletionSpec(
                        delete_user_indices={},
                        override_assistant={cid: "Got it, thanks for sharing."},
                        forbidden_after_delete=(item_a.lower(),),
                    )
                )
                chunks_t1, req_t1, _, del_spec_t1, _ = _finalize_chunk_identities(
                    rng,
                    flipped_raw,
                    req_base,
                    None,
                    raw_del_t1,
                    preserve_session_nums=True,
                )
                row_t1 = _build_row(
                    row_id=f"syn_tms_spk_{len(items):05d}",
                    family="speaker_preference",
                    subkind="speaker_attribution_flip",
                    query=q,
                    chunks=chunks_t1,
                    answer=f"{_format_cites(req_t1)} {ans_flip}",
                    is_abstain=False,
                    required_chunk_ids=req_t1,
                    twin_pair_id=pair_id,
                    twin_role="speaker_flip_t1",
                    audit_meta={
                        "topic": topic,
                        "ask_user": ask_user,
                        "user_item": item_b,
                        "assistant_item": item_a,
                    },
                )
                items.append((row_t1, chunks_t1, del_spec_t1))

        else:
            # Preference evolution & constraint-based recommendation across ALL 8 scenarios!
            sc = _PREFERENCE_SCENARIOS[sub_idx % len(_PREFERENCE_SCENARIOS)]
            d_old = anchor_date
            d_new = anchor_date + dt.timedelta(days=rng.randint(15, 95))
            ch_old = _SessionChunk(
                chunk_id=1,
                session_num=1,
                date=d_old,
                user_sentences=[
                    sc["chatter"],
                    f"Back in {d_old.isoformat()}, I used to enjoy {sc['old_pref']}.",
                ],
                assistant_reply="Good to know what you liked back then.",
            )
            ch_new = _SessionChunk(
                chunk_id=2,
                session_num=2,
                date=d_new,
                user_sentences=[
                    f"On {d_new.isoformat()}, I permanently gave up {sc['old_pref']} because of {sc['reason']}.",
                    f"Instead, I now strictly prefer {sc['new_pref']}.",
                ],
                assistant_reply="I will keep your updated preference in mind for future suggestions.",
            )
            avoid = {d_old, d_new}
            dists = _make_distractor_chunks(
                rng, count=chunks_per_row - 2, start_temp_id=10, base_date=anchor_date, avoid_dates=avoid
            )
            # Alternate putting newer preference earlier vs later in buffer so date beats slot order
            raw_all = (
                [ch_new, dists[0], ch_old] + dists[1:]
                if sub_idx % 2 == 0
                else [dists[0], ch_old, dists[1], ch_new] + dists[2:]
            )
            raw_del = _DeletionSpec(
                delete_user_indices={2: {1}},
                override_assistant={},
                forbidden_after_delete=(sc["new_pref"].lower(),),
            )
            chunks_all, req_ids, bridge_ids, del_spec, _ = _finalize_chunk_identities(
                rng, raw_all, [2], [1, 2], raw_del
            )
            row = _build_row(
                row_id=f"syn_tms_spk_{len(items):05d}",
                family="speaker_preference",
                subkind=f"preference_evolution_{sc['topic']}",
                query=sc["question"],
                chunks=chunks_all,
                answer=f"{_format_cites(req_ids)} {sc['answer_val']}",
                is_abstain=False,
                required_chunk_ids=req_ids,
                bridge_chunk_ids=bridge_ids,
                twin_pair_id=pair_id,
                twin_role="standalone",
                audit_meta={"topic": sc["topic"], "old_date": d_old.isoformat(), "new_date": d_new.isoformat()},
            )
            items.append((row, chunks_all, del_spec))

    return items[:n_target]


def _build_knowledge_update_items(
    rng: random.Random,
    n_target: int,
    chunks_per_row: int,
) -> List[Tuple[Dict[str, Any], List[_SessionChunk], _DeletionSpec]]:
    """Generate `n_target` out-of-order Knowledge Update rows with `slot_reorder_t0` & `date_swap_t1` twins."""
    items: List[Tuple[Dict[str, Any], List[_SessionChunk], _DeletionSpec]] = []
    pair_idx = 0
    base_epoch = dt.date(2024, 1, 20)

    while len(items) < n_target:
        tpl = _UPDATE_TEMPLATES[pair_idx % len(_UPDATE_TEMPLATES)]
        pair_id = f"tms_ku_pair_{pair_idx:04d}"
        pair_idx += 1
        v_old, v_new = rng.sample(list(tpl["values"]), 2)
        d_old = base_epoch + dt.timedelta(days=rng.randint(0, 520))
        d_new = d_old + dt.timedelta(days=rng.randint(14, 110))

        ch_old = _SessionChunk(
            chunk_id=1,
            session_num=1,
            date=d_old,
            user_sentences=[
                tpl["chatter"],
                tpl["old_stmt"].format(v_old=v_old),
            ],
            assistant_reply="Thanks for sharing that update.",
        )
        ch_new = _SessionChunk(
            chunk_id=2,
            session_num=2,
            date=d_new,
            user_sentences=[
                tpl["cancel_stmt"].format(d_new=d_new.isoformat(), v_old=v_old),
                tpl["new_stmt"].format(v_old=v_old, v_new=v_new),
            ],
            assistant_reply="Noted the permanent change in your records.",
        )
        avoid = {d_old, d_new}
        dists = _make_distractor_chunks(
            rng, count=chunks_per_row - 2, start_temp_id=10, base_date=d_old, avoid_dates=avoid
        )
        # Deliberately place NEWER dated session BEFORE OLDER dated session in buffer!
        raw_base = [ch_new, dists[0], ch_old] + dists[1:]
        raw_del = _DeletionSpec(
            delete_user_indices={2: {1}},
            override_assistant={},
            forbidden_after_delete=(v_new.lower(),),
        )
        chunks_base, req_base, bridge_base, del_spec_base, id_map_base = _finalize_chunk_identities(
            rng, raw_base, [2], [1, 2], raw_del
        )
        cid_old, cid_new = id_map_base[1], id_map_base[2]
        q = tpl["question"]
        row_base = _build_row(
            row_id=f"syn_tms_ku_{len(items):05d}",
            family="knowledge_update",
            subkind="out_of_order_supersession",
            query=q,
            chunks=chunks_base,
            answer=f"{_format_cites(req_base)} {v_new}",
            is_abstain=False,
            required_chunk_ids=req_base,
            bridge_chunk_ids=bridge_base,
            twin_pair_id=pair_id,
            twin_role="base",
            audit_meta={"old_date": d_old.isoformat(), "new_date": d_new.isoformat(), "v_old": v_old, "v_new": v_new},
        )
        items.append((row_base, chunks_base, del_spec_base))

        # Slot-reordered T0 twin (older first, newer last -> same winner v_new)
        if len(items) < n_target:
            rev_chunks = list(reversed(chunks_base))
            chunks_t0, req_t0, bridge_t0, del_spec_t0, _ = _finalize_chunk_identities(
                rng,
                rev_chunks,
                req_base,
                bridge_base,
                del_spec_base,
                preserve_session_nums=True,
            )
            row_t0 = _build_row(
                row_id=f"syn_tms_ku_{len(items):05d}",
                family="knowledge_update",
                subkind="supersession_slot_reorder",
                query=q,
                chunks=chunks_t0,
                answer=f"{_format_cites(req_t0)} {v_new}",
                is_abstain=False,
                required_chunk_ids=req_t0,
                bridge_chunk_ids=bridge_t0,
                twin_pair_id=pair_id,
                twin_role="slot_reorder_t0",
                audit_meta={"old_date": d_old.isoformat(), "new_date": d_new.isoformat(), "v_old": v_old, "v_new": v_new},
            )
            items.append((row_t0, chunks_t0, del_spec_t0))

        # Meaning-flipping T1 date-swap twin: IDENTICAL slot positions (slot 0 keeps v_new, slot 2
        # keeps v_old), but dates & supersession direction swap -> winner FLIPS from v_new to v_old!
        if len(items) < n_target:
            swapped_raw: List[_SessionChunk] = []
            for c in chunks_base:
                if c.chunk_id == cid_new:
                    swapped_raw.append(
                        _SessionChunk(
                            chunk_id=c.chunk_id,
                            session_num=c.session_num,
                            date=d_old,
                            user_sentences=[
                                tpl["chatter"],
                                tpl["old_stmt"].format(v_old=v_new),
                            ],
                            assistant_reply="Thanks for sharing that update.",
                        )
                    )
                elif c.chunk_id == cid_old:
                    swapped_raw.append(
                        _SessionChunk(
                            chunk_id=c.chunk_id,
                            session_num=c.session_num,
                            date=d_new,
                            user_sentences=[
                                tpl["cancel_stmt"].format(d_new=d_new.isoformat(), v_old=v_new),
                                tpl["new_stmt"].format(v_old=v_new, v_new=v_old),
                            ],
                            assistant_reply="Noted the permanent change in your records.",
                        )
                    )
                else:
                    swapped_raw.append(c.clone())
            raw_del_t1 = _DeletionSpec(
                delete_user_indices={cid_old: {1}},
                override_assistant={},
                forbidden_after_delete=(v_old.lower(),),
            )
            chunks_t1, req_t1, bridge_t1, del_spec_t1, _ = _finalize_chunk_identities(
                rng,
                swapped_raw,
                [cid_old],
                [cid_new, cid_old],
                raw_del_t1,
                preserve_session_nums=True,
            )
            row_t1 = _build_row(
                row_id=f"syn_tms_ku_{len(items):05d}",
                family="knowledge_update",
                subkind="supersession_date_swap",
                query=q,
                chunks=chunks_t1,
                answer=f"{_format_cites(req_t1)} {v_old}",
                is_abstain=False,
                required_chunk_ids=req_t1,
                bridge_chunk_ids=bridge_t1,
                twin_pair_id=pair_id,
                twin_role="date_swap_t1",
                audit_meta={"old_date": d_old.isoformat(), "new_date": d_new.isoformat(), "v_old": v_new, "v_new": v_old},
            )
            items.append((row_t1, chunks_t1, del_spec_t1))

    return items[:n_target]


def validate_generated_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    eval_exclude_hashes: Optional[Set[str]] = None,
    expected_chunks_per_row: Optional[int] = None,
) -> Dict[str, Any]:
    """Fail-closed audit verifying schema, citations, 1-2 digit IDs, uniform chunk count,
    zero-leakage, and 1:1 `(D+, D-)` pairing."""
    by_family: Dict[str, int] = {}
    d_plus_by_pair: Dict[str, Mapping[str, Any]] = {}
    d_minus_by_pair: Dict[str, Mapping[str, Any]] = {}
    seen_ids: Set[str] = set()
    chunk_counts_seen: Set[int] = set()
    cite_re = re.compile(r"\[mem:(\d+)\]")

    for idx, row in enumerate(rows):
        rid = str(row.get("id") or "")
        if not rid or rid in seen_ids:
            raise ValueError(f"Duplicate or missing row id at index {idx}: {rid!r}")
        seen_ids.add(rid)

        if row.get("domain") != DOMAIN_NAME:
            raise ValueError(f"Row {rid} has unexpected domain={row.get('domain')!r}")

        # Zero-leakage metadata guard
        for key in ("id", "domain", "source", "family", "subkind"):
            low = str(row.get(key) or "").lower()
            for marker in _FORBIDDEN_META_MARKERS:
                if marker in low:
                    raise ValueError(f"Row {rid} {key}={low!r} matched forbidden eval marker {marker!r}")

        q = str(row.get("query") or "")
        if not q or row.get("question") != q:
            raise ValueError(f"Row {rid} missing or mismatched query/question")
        if eval_exclude_hashes:
            qh = hashlib.sha256(_normalize_question(q).encode("utf-8")).hexdigest()
            if qh in eval_exclude_hashes:
                raise ValueError(f"Row {rid} query collided with held-out eval question: {q!r}")

        fam = str(row.get("family") or "")
        by_family[fam] = by_family.get(fam, 0) + 1

        is_abs = bool(row.get("is_abstain"))
        ans = str(row.get("answer") or "")
        doc_txt = str(row.get("doc_txt") or "")
        req_ids = list(row.get("required_chunk_ids") or [])
        chunks = list(row.get("chunks") or [])
        if not chunks or not doc_txt:
            raise ValueError(f"Row {rid} has empty chunks or doc_txt")
        chunk_counts_seen.add(len(chunks))
        if expected_chunks_per_row is not None and len(chunks) != int(expected_chunks_per_row):
            raise ValueError(
                f"Row {rid} has {len(chunks)} chunks != expected uniform chunks_per_row={expected_chunks_per_row}"
            )

        chunk_ids = []
        session_nums = []
        for ch in chunks:
            m = re.match(r"^\[mem:(\d+)\]\s+Session\s+(\d+)\s+\(\d{4}-\d{2}-\d{2}\):\n", str(ch))
            if not m:
                raise ValueError(f"Row {rid} chunk violates canonical header format: {str(ch)[:80]!r}")
            cid_i = int(m.group(1))
            if cid_i < 1 or cid_i > max(CHUNK_ID_POOL_MAX, len(chunks)):
                raise ValueError(
                    f"Row {rid} chunk ID {cid_i} outside concise 1..={max(CHUNK_ID_POOL_MAX, len(chunks))} range"
                )
            chunk_ids.append(cid_i)
            session_nums.append(int(m.group(2)))
        if len(set(chunk_ids)) != len(chunk_ids):
            raise ValueError(f"Row {rid} has duplicate chunk IDs: {chunk_ids}")
        if len(set(session_nums)) != len(session_nums):
            raise ValueError(f"Row {rid} has duplicate session numbers: {session_nums}")

        if is_abs:
            if ans != ABSTAIN_GOLD_TEXT:
                raise ValueError(f"Abstain row {rid} answer {ans!r} != {ABSTAIN_GOLD_TEXT!r}")
            if not ans.startswith("I cannot determine"):
                raise ValueError(f"Abstain row {rid} answer must start with Brier-aligned 'I cannot determine': {ans!r}")
            if req_ids:
                raise ValueError(f"Abstain row {rid} must have empty required_chunk_ids")
        else:
            cited = [int(x) for x in cite_re.findall(ans)]
            if not cited:
                raise ValueError(f"Positive row {rid} answer missing [mem:ID] citation: {ans!r}")
            if set(cited) != set(req_ids):
                raise ValueError(f"Positive row {rid} cited {cited} != required_chunk_ids {req_ids}")
            if not set(req_ids).issubset(set(chunk_ids)):
                raise ValueError(f"Positive row {rid} required_chunk_ids {req_ids} not in chunks {chunk_ids}")

        mpid = row.get("minimal_pair_id")
        mrole = row.get("minimal_pair_role")
        if mpid is not None:
            if mrole == "d_plus":
                if is_abs:
                    raise ValueError(f"Row {rid} has d_plus role with is_abstain=True")
                d_plus_by_pair[str(mpid)] = row
            elif mrole == "d_minus":
                if not is_abs:
                    raise ValueError(f"Row {rid} has d_minus role with is_abstain=False")
                d_minus_by_pair[str(mpid)] = row
            else:
                raise ValueError(f"Row {rid} has invalid minimal_pair_role={mrole!r}")

    if len(chunk_counts_seen) > 1:
        raise ValueError(
            f"Generated dataset must have uniform chunk count across all rows (got {sorted(chunk_counts_seen)})"
        )
    if set(d_plus_by_pair.keys()) != set(d_minus_by_pair.keys()):
        raise ValueError(
            f"Minimal-deletion (D+, D-) pair mismatch: "
            f"{len(d_plus_by_pair)} D+ vs {len(d_minus_by_pair)} D-"
        )
    for mpid, dp in d_plus_by_pair.items():
        dm = d_minus_by_pair[mpid]
        if dp["query"] != dm["query"]:
            raise ValueError(f"Minimal pair {mpid} query mismatch between D+ and D-")
        if len(dp["chunks"]) != len(dm["chunks"]):
            raise ValueError(f"Minimal pair {mpid} chunk count mismatch between D+ and D-")
        if dp["doc_txt"] == dm["doc_txt"]:
            raise ValueError(f"Minimal pair {mpid} D- doc_txt is identical to D+")
        n_diff_chunks = sum(
            1 for c_pos, c_neg in zip(dp["chunks"], dm["chunks"]) if c_pos != c_neg
        )
        if n_diff_chunks != 1:
            raise ValueError(
                f"Minimal pair {mpid} must differ in exactly 1 chunk (got {n_diff_chunks})"
            )

    return {
        "total_rows": len(rows),
        "by_family": by_family,
        "minimal_pairs": len(d_plus_by_pair),
        "chunks_per_row": next(iter(chunk_counts_seen)) if chunk_counts_seen else 0,
    }


def generate_temporal_multisession_rows(
    *,
    n_rows: int = 1000,
    seed: int = 20261226,
    eval_exclude_paths: Sequence[Path] = (),
    chunks_per_row: int = DEFAULT_CHUNKS_PER_ROW,
) -> List[Dict[str, Any]]:
    """Deterministically generate `n_rows` commercial-clean synthetic multi-session SFT rows."""
    if n_rows < 20:
        raise ValueError(f"n_rows must be >= 20 to populate all 5 families (got {n_rows})")
    cpr = int(chunks_per_row)
    if cpr < MIN_CHUNKS_PER_ROW or cpr > MAX_CHUNKS_PER_ROW:
        raise ValueError(
            f"chunks_per_row must be in {MIN_CHUNKS_PER_ROW}..={MAX_CHUNKS_PER_ROW} (got {chunks_per_row})"
        )
    rng = random.Random(int(seed))
    eval_hashes = _extract_eval_question_hashes(eval_exclude_paths) if eval_exclude_paths else set()

    # Exact 25% / 25% / 15% / 10% / 25% family allocation
    n_abstain = max(1, int(round(0.25 * n_rows)))
    n_temporal = max(1, int(round(0.25 * n_rows)))
    n_counting = max(1, int(round(0.25 * n_rows)))
    n_speaker_pref = max(1, int(round(0.15 * n_rows)))
    n_ku = n_rows - n_temporal - n_counting - n_speaker_pref - n_abstain
    if n_ku < 1:
        deficit = 1 - n_ku
        n_temporal = max(1, n_temporal - deficit)
        n_ku = n_rows - n_temporal - n_counting - n_speaker_pref - n_abstain

    temp_items = _build_temporal_items(rng, n_temporal, cpr)
    cnt_items = _build_counting_items(rng, n_counting, cpr)
    spk_items = _build_speaker_pref_items(rng, n_speaker_pref, cpr)
    ku_items = _build_knowledge_update_items(rng, n_ku, cpr)

    pos_groups = [temp_items, cnt_items, spk_items, ku_items]
    total_pos = sum(len(g) for g in pos_groups)
    if n_abstain > total_pos:
        raise ValueError(f"Cannot pair {n_abstain} D- rows with only {total_pos} D+ rows")

    # Select `n_abstain` D+ parents proportionally across all 4 positive families for 1:1 (D+, D-) pairing
    quotas = [int(round(n_abstain * len(g) / total_pos)) for g in pos_groups]
    quotas = [min(len(g), max(1, q)) for q, g in zip(quotas, pos_groups)]
    while sum(quotas) > n_abstain:
        i_max = max(range(len(quotas)), key=lambda i: quotas[i])
        quotas[i_max] -= 1
    while sum(quotas) < n_abstain:
        i_room = max(range(len(quotas)), key=lambda i: len(pos_groups[i]) - quotas[i])
        quotas[i_room] += 1

    abstain_rows: List[Dict[str, Any]] = []
    pair_seq = 0
    for grp, q_cnt in zip(pos_groups, quotas):
        chosen_indices = rng.sample(range(len(grp)), q_cnt)
        for idx in sorted(chosen_indices):
            d_plus_row, orig_chunks, del_spec = grp[idx]
            mpid = f"minpair_{pair_seq:04d}"
            pair_seq += 1
            d_plus_row["minimal_pair_id"] = mpid
            d_plus_row["minimal_pair_role"] = "d_plus"

            d_minus_chunks = _apply_minimal_deletion(orig_chunks, del_spec)
            d_minus_row = _build_row(
                row_id=f"syn_tms_abs_{len(abstain_rows):05d}",
                family="minimal_deletion_abstain",
                subkind=f"minimal_delete_{d_plus_row['family']}",
                query=d_plus_row["query"],
                chunks=d_minus_chunks,
                answer=ABSTAIN_GOLD_TEXT,
                is_abstain=True,
                required_chunk_ids=[],
                twin_pair_id=None,
                twin_role="minimal_delete_d_minus",
                minimal_pair_id=mpid,
                minimal_pair_role="d_minus",
                audit_meta={
                    "parent_d_plus_id": d_plus_row["id"],
                    "parent_family": d_plus_row["family"],
                    "parent_subkind": d_plus_row["subkind"],
                },
            )
            dm_low = d_minus_row["doc_txt"].lower()
            for forbidden in del_spec.forbidden_after_delete:
                if forbidden and forbidden in dm_low:
                    raise RuntimeError(
                        f"Minimal deletion failed for {mpid}: fact fragment {forbidden!r} still present in D-"
                    )
            abstain_rows.append(d_minus_row)

    all_rows: List[Dict[str, Any]] = []
    for grp in pos_groups:
        all_rows.extend(r for r, _, _ in grp)
    all_rows.extend(abstain_rows)
    rng.shuffle(all_rows)

    validate_generated_rows(all_rows, eval_exclude_hashes=eval_hashes, expected_chunks_per_row=cpr)
    return all_rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Generate synthetic commercial-clean zero-leakage Temporal, Multi-Session, "
            "Speaker/Preference, Knowledge-Update, and Minimal-Deletion Abstention SFT JSONL."
        )
    )
    ap.add_argument("--out", required=True, help="Output JSONL path")
    ap.add_argument("--n-rows", type=int, default=1000, help="Total rows to generate (default 1000)")
    ap.add_argument("--seed", type=int, default=20261226, help="Deterministic PRNG seed")
    ap.add_argument(
        "--chunks-per-row",
        type=int,
        default=DEFAULT_CHUNKS_PER_ROW,
        help=f"Uniform chunk count across every positive & abstention row in {MIN_CHUNKS_PER_ROW}..={MAX_CHUNKS_PER_ROW} (default {DEFAULT_CHUNKS_PER_ROW})",
    )
    ap.add_argument(
        "--eval-exclude",
        action="append",
        default=[],
        help="Optional eval JSON/JSONL file(s) to enforce zero question overlap against",
    )
    args = ap.parse_args(argv)

    exclude_paths = [Path(p) for p in args.eval_exclude if str(p).strip()]
    rows = generate_temporal_multisession_rows(
        n_rows=int(args.n_rows),
        seed=int(args.seed),
        eval_exclude_paths=exclude_paths,
        chunks_per_row=int(args.chunks_per_row),
    )
    summary = validate_generated_rows(rows, expected_chunks_per_row=int(args.chunks_per_row))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        f"Wrote {summary['total_rows']} synthetic temporal/multi-session rows -> {out_path} "
        f"(chunks_per_row={summary['chunks_per_row']}, families={summary['by_family']}, "
        f"minimal_pairs={summary['minimal_pairs']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
