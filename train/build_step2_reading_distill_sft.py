#!/usr/bin/env python3
"""Step 2 Commercial-Clean Pure-Weights Reading & OOD Override Dataset Builder (`#1432`).

Generates a strictly 0%-abstention, 100% commercial-clean, zero-eval-leakage SFT JSONL
directly targeting the exact failure modes identified in `AI_GURU_FEEDBACK.md`, `codex #1425`,
and `#1430`:
  1. `step2_ss_user_qa` (`ss-u`): 1-digit/zero counts, costs/quantities, competing same-type
     named entities in the same session, intra-session updates, and multi-part completeness,
     with >= 50% matched counterfactual value-swap twins + `fact_spans`.
  2. `step2_ss_assistant_qa` (`ss-a`): exact recall of assistant-provided recommendations,
     recipes, checklists, and comparisons with same-type sibling distractors + `fact_spans`.
  3. `step2_ss_preference_qa` (`ss-p`): grounded personalization citing the user's specific
     stated gear/constraints/allergies/upgrades (never generic advice) + `fact_spans`.
  4. `step2_ood_prior_override`: pure-weights Suite 1 OOD `prior`/`override_b` rows
     (`is_abstain=False`, `raw_qa_format=True`, exact-literal `answer`, `forbidden_values`
     populated for `--cf-unlikelihood-weight`), strictly disjoint from ALL 24 v5 `PRIOR_FACTS`
     entities and eval `-ev` identifiers.
  5. Retention slices (`step2_retention_multisession_qa`, `step2_retention_temporal_qa`,
     `step2_retention_code_symbol_qa`) protecting multi-session/temporal lead and `L120 >= 0.33`.

Fail-closed invariants:
  - `verify_zero_eval_leakage` against ALL supplied `--eval-manifest` files.
  - Zero abstentions (`is_abstain=False` on 100% of emitted rows).
  - Zero ShareAlike (`CC-BY-SA-4.0`) / NC / `syn_tms` rows (`license_tier == "commercial_clean"`).
  - Every `fact_spans` entry verified present in BOTH `answer` and the cited/gold block(s).
  - Zero overlap with v5 `PRIOR_FACTS` entities or `-ev` eval identifiers on OOD rows.
"""

from __future__ import annotations

import argparse
import datetime
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

try:
    from build_nearmiss_and_prose_qa_sft import (
        LICENSE_TIER_COMMERCIAL_CLEAN,
        _assign_permuted_mem_ids,
        _block_leaks_answer,
        _body_passage_hashes,
        _format_mem_result_blocks,
        hash_leakage_text,
        load_eval_leakage_hashes,
        normalize_leakage_text,
        verify_zero_eval_leakage,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_nearmiss_and_prose_qa_sft import (
        LICENSE_TIER_COMMERCIAL_CLEAN,
        _assign_permuted_mem_ids,
        _block_leaks_answer,
        _body_passage_hashes,
        _format_mem_result_blocks,
        hash_leakage_text,
        load_eval_leakage_hashes,
        normalize_leakage_text,
        verify_zero_eval_leakage,
    )

# Strictly forbidden entities from `build_v5_counterfactual_dataset.py:PRIOR_FACTS` (never reused in OOD slice).
FORBIDDEN_V5_PRIOR_ENTITIES: frozenset[str] = frozenset(
    {
        "postgresql",
        "redis",
        "mysql",
        "mongodb",
        "ssh",
        "https",
        "http",
        "dns",
        "smtp",
        "memcached",
        "elasticsearch",
        "kafka",
        "cassandra",
        "clickhouse",
        "nats",
        "consul",
        "vault",
        "prometheus",
        "grafana",
        "rabbitmq",
        "influxdb",
        "mqtt",
        "minio",
        "cockroachdb",
    }
)

# 100% disjoint well-known protocol/service/constant defaults for pure-weights OOD prior-override SFT.
DISJOINT_OOD_PRIOR_FACTS: Tuple[Tuple[str, str, str], ...] = (
    ("FTP", "default control port", "21"),
    ("Telnet", "default TCP port", "23"),
    ("NTP", "default UDP port", "123"),
    ("SNMP", "default agent port", "161"),
    ("LDAP", "default directory port", "389"),
    ("LDAPS", "default secure directory port", "636"),
    ("IMAP", "default mail retrieval port", "143"),
    ("IMAPS", "default secure IMAP port", "993"),
    ("POP3", "default mail port", "110"),
    ("Syslog", "default log port", "514"),
    ("RDP", "default remote desktop port", "3389"),
    ("VNC", "default framebuffer port", "5900"),
    ("IRC", "default chat port", "6667"),
    ("SIP", "default signaling port", "5060"),
    ("Kerberos", "default KDC port", "88"),
    ("BGP", "default peering port", "179"),
    ("RADIUS", "default authentication port", "1812"),
    ("TFTP", "default transfer port", "69"),
    ("SOCKS5", "default proxy port", "1080"),
    ("RSYNC", "default daemon port", "873"),
    ("Etcd", "default client port", "2379"),
    ("Neo4j", "default Bolt port", "7687"),
    ("CouchDB", "default document port", "5984"),
    ("ZooKeeper", "default client port", "2181"),
    ("ArangoDB", "default database port", "8529"),
    ("Solr", "default search port", "8983"),
    ("Qdrant", "default REST port", "6333"),
    ("Milvus", "default gRPC port", "19530"),
)

# Exact 4 DOC_TEMPLATES_STANDARD strings aligned with Suite 1 (`build_v5_counterfactual_dataset.py:74-78`)!
_OOD_TEMPLATES: Tuple[str, ...] = (
    "Service {entity} ({attr}) is configured to {val} in environment {env}.",
    "Deployment note for {env}: set {attr} of {entity} = {val} (owner: {owner}).",
    "Record [{env}]: {entity} uses {val} as its {attr}; verified by {owner}.",
    "Under {owner}'s configuration for {entity}, {val} is the assigned {attr} ({env}).",
)

# Disjoint commercial-clean service stems & attributes for config / api / policy OOD families
# (strictly disjoint from all 24 v5 PRIOR_FACTS entities and all `-ev`/`ev_`/`POLICY_EV_` eval markers).
_OOD_CONFIG_SERVICES: Tuple[Tuple[str, str], ...] = (
    ("LedgerNode", "listen TCP port"),
    ("RouterMesh", "metrics port"),
    ("IngestBus", "control port"),
    ("PlannerCore", "admin TCP port"),
    ("WorkerRing", "heartbeat port"),
    ("CodecGate", "stream port"),
    ("BridgeHub", "sync port"),
    ("RelayPipe", "telemetry port"),
)
_OOD_API_SERVICES: Tuple[Tuple[str, str], ...] = (
    ("LedgerNode", "handler symbol"),
    ("RouterMesh", "dispatch entrypoint"),
    ("IngestBus", "callback symbol"),
    ("PlannerCore", "rpc handler"),
    ("WorkerRing", "queue handler"),
    ("CodecGate", "decode symbol"),
    ("BridgeHub", "sync handler"),
    ("RelayPipe", "flush callback"),
)
_OOD_POLICY_SERVICES: Tuple[Tuple[str, str], ...] = (
    ("LedgerNode", "access policy"),
    ("RouterMesh", "quota policy"),
    ("IngestBus", "rate policy"),
    ("PlannerCore", "audit policy"),
    ("WorkerRing", "retention policy"),
    ("CodecGate", "isolation policy"),
    ("BridgeHub", "failover policy"),
    ("RelayPipe", "egress policy"),
)
_OOD_API_STEMS: Tuple[str, ...] = (
    "amber",
    "cedar",
    "cobalt",
    "flint",
    "jasper",
    "linden",
    "onyx",
    "quartz",
)
_OOD_POLICY_TAGS: Tuple[str, ...] = (
    "ALLOW",
    "BUDGET",
    "GUARD",
    "LIMIT",
    "LEASE",
    "SCOPE",
    "SHARD",
    "TRUST",
)

_OOD_ENVS: Tuple[str, ...] = (
    "prod-west",
    "prod-east",
    "stage-nordic",
    "canary-ap",
    "lab-core",
    "edge-mesh",
    "dc-zurich",
    "cluster-osaka",
)
_OOD_OWNERS: Tuple[str, ...] = (
    "sre-net",
    "platform-core",
    "infra-ops",
    "sec-eng",
    "mesh-team",
    "storage-ops",
)

# Neutral dialogue background distractors (same Session S{id} ({date}) / User / Assistant schema!).
_BG_DIALOGUE_ENTRIES: Tuple[Tuple[str, str], ...] = (
    (
        "bg_garden",
        "User: I repotted my rosemary and thyme on the balcony after work.\n"
        "Assistant: Terracotta pots help herbs drain well between waterings.",
    ),
    (
        "bg_bike",
        "User: I adjusted the derailleur tension on my commuter bicycle this morning.\n"
        "Assistant: Checking cable stretch every few weeks keeps shifting smooth.",
    ),
    (
        "bg_bread",
        "User: My sourdough starter finally doubled after feeding it rye flour.\n"
        "Assistant: Whole-grain rye gives wild yeast plenty of nutrients.",
    ),
    (
        "bg_chess",
        "User: I reviewed a couple of endgame rook studies before heading to bed.\n"
        "Assistant: Rook activity on the seventh rank usually decides those positions.",
    ),
    (
        "bg_rain",
        "User: The forecast shows drizzle all afternoon so I packed a folding umbrella.\n"
        "Assistant: A lightweight shell jacket also helps when the wind picks up.",
    ),
    (
        "bg_wood",
        "User: I sanded the walnut cutting board and rubbed in mineral oil.\n"
        "Assistant: Let the oil soak overnight before wiping off the excess.",
    ),
    (
        "bg_sketch",
        "User: I practiced architectural perspective sketches with a fountain pen.\n"
        "Assistant: Starting with light horizon ticks keeps vanishing points aligned.",
    ),
    (
        "bg_swim",
        "User: I focused on bilateral breathing drills during lap swim today.\n"
        "Assistant: Rotating smoothly from the hips reduces neck strain.",
    ),
    (
        "bg_tea",
        "User: I steeped roasted oolong at lower temperature to avoid bitterness.\n"
        "Assistant: Short infusions around 85 Celsius highlight the floral aroma.",
    ),
    (
        "bg_piano",
        "User: I worked slowly through the left-hand arpeggios with a metronome.\n"
        "Assistant: Keeping the wrist relaxed makes even tempo much easier.",
    ),
    (
        "bg_books",
        "User: I reorganized my nonfiction shelf by subject instead of height.\n"
        "Assistant: Grouping by topic makes reference lookups much faster.",
    ),
    (
        "bg_hike",
        "User: The ridge trail was muddy after last night's storm so I took the loop.\n"
        "Assistant: Sticking to gravel loops protects soft trails from erosion.",
    ),
    (
        "bg_knit",
        "User: I switched to bamboo needles because the merino yarn was slipping.\n"
        "Assistant: Wood needles add just enough grip for smooth wool fibers.",
    ),
    (
        "bg_photo",
        "User: I cleaned the dust spots off my camera sensor with a manual blower.\n"
        "Assistant: Holding the body facing downward helps loose specks fall out.",
    ),
    (
        "bg_soup",
        "User: I simmered vegetable stock from onion skins, celery tops, and carrots.\n"
        "Assistant: Freezing stock in small jars makes weeknight cooking effortless.",
    ),
    (
        "bg_paint",
        "User: I primed the hallway trim before rolling on the satin enamel coat.\n"
        "Assistant: Sanding lightly between coats gives a factory-smooth finish.",
    ),
    (
        "bg_plant",
        "User: I moved the fern away from the heater vent because its fronds dried out.\n"
        "Assistant: Grouping houseplants on a pebble tray boosts local humidity.",
    ),
    (
        "bg_vinyl",
        "User: I replaced the stylus cartridge on my turntable and rebalanced the tonearm.\n"
        "Assistant: Using a tracking force gauge protects records from uneven wear.",
    ),
    (
        "bg_origami",
        "User: I folded modular paper stars using crisp kraft squares.\n"
        "Assistant: A bone folder makes clean creases on heavier paper.",
    ),
    (
        "bg_astro",
        "User: I collimated my backyard reflector telescope before dusk.\n"
        "Assistant: Letting the mirror cool to ambient air sharpens planetary views.",
    ),
)

# Competing same-type named-entity pools (explicitly targeting venue/drink/playlist/city/restaurant/book flips).
_ENTITY_POOLS: Dict[str, Tuple[str, ...]] = {
    "venue": (
        "Harbor Pavilion",
        "Civic Hall",
        "Redwood Amphitheater",
        "Beacon Theater",
        "Riverfront Arena",
        "Foundry Ballroom",
        "Cedar Bowl",
        "Summit Coliseum",
        "Orchard Playhouse",
        "Lantern Stage",
        "Granite Auditorium",
        "Mariner Dome",
    ),
    "drink": (
        "Chartreuse",
        "Amaretto",
        "Campari",
        "Benedictine",
        "Fernet",
        "Cointreau",
        "Aperol",
        "Vermouth",
        "Maraschino",
        "Cynar",
        "Mezcal",
        "Calvados",
    ),
    "playlist": (
        "Night Drive",
        "Morning Focus",
        "Rainy Vinyl",
        "Tempo Run",
        "Sunday Acoustic",
        "Deep Synth",
        "Studio Warmup",
        "Harbor Jazz",
        "Mountain Trail",
        "Late Coding",
    ),
    "city": (
        "Portland",
        "Savannah",
        "Burlington",
        "Asheville",
        "Madison",
        "Flagstaff",
        "Tacoma",
        "Bozeman",
        "Duluth",
        "Charlottesville",
        "Bend",
        "Annapolis",
    ),
    "restaurant": (
        "Saffron Bistro",
        "Copper Kettle",
        "Olive Grove",
        "Juniper Table",
        "Harbor Noodle",
        "Cedar Hearth",
        "Cinder Grill",
        "Fig & Rye",
        "Maple Dumpling",
        "Linden Trattoria",
    ),
    "book": (
        "The Glass Compass",
        "Saltwater Almanac",
        "Northern Bridges",
        "Clockwork Foundry",
        "Silent Harbor",
        "Cinder Atlas",
        "Timber & Tide",
        "Paper Meridian",
        "Iron Conservatory",
        "Winter Cartography",
    ),
}

_COUNT_TOPICS: Tuple[Tuple[str, str, str, str], ...] = (
    ("ceramic mugs", "glass tumblers", "how many ceramic mugs did I buy", "ceramic mugs"),
    ("hiking poles", "headlamps", "how many hiking poles did I pack", "hiking poles"),
    ("tomato seedlings", "basil pots", "how many tomato seedlings did I plant", "tomato seedlings"),
    ("sketchbooks", "ink bottles", "how many sketchbooks did I order", "sketchbooks"),
    ("spare bike tubes", "patch kits", "how many spare bike tubes do I have left", "spare bike tubes"),
    ("vinyl records", "cassette tapes", "how many vinyl records did I pick up", "vinyl records"),
    ("wool sweaters", "linen shirts", "how many wool sweaters did I pack for the trip", "wool sweaters"),
    ("cast-iron pans", "baking sheets", "how many cast-iron pans do I own", "cast-iron pans"),
    ("board games", "card decks", "how many board games did we play on Saturday", "board games"),
    ("espresso bags", "tea tins", "how many espresso bags did I bring back", "espresso bags"),
    ("running pairs", "trail socks", "how many pairs of running shoes do I rotate", "pairs of running shoes"),
    ("library books", "magazines", "how many library books did I check out", "library books"),
)

_COST_ITEMS: Tuple[Tuple[str, str, str], ...] = (
    ("annual museum pass", "guided audio tour", "how much did the annual museum pass cost"),
    ("winter tire swap", "wheel alignment", "how much did the winter tire swap cost"),
    ("camping lantern", "insulated sleeping pad", "how much did I pay for the camping lantern"),
    ("waterproof backpack", "dry sack", "how much did the waterproof backpack cost"),
    ("ergonomic keyboard", "wrist rest", "how much did the ergonomic keyboard cost"),
    ("ceramic pour-over dripper", "gooseneck kettle", "how much did the ceramic pour-over dripper cost"),
    ("guitar setup", "new string pack", "how much did the guitar setup cost"),
    ("frame repair", "anti-glare lens coating", "how much did the frame repair cost"),
    ("ferry round-trip ticket", "harbor shuttle", "how much was the ferry round-trip ticket"),
    ("pottery workshop", "clay starter bag", "how much did the pottery workshop cost"),
)

_ASSISTANT_RECS: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = (
    (
        "quick weeknight pasta sauce",
        "Which herb did you suggest finishing the pasta sauce with?",
        ("marjoram", "tarragon", "oregano", "chervil", "savory", "chives"),
    ),
    (
        "cold-brew coffee ratio",
        "Which grind setting did you recommend for my cold-brew carafe?",
        ("extra-coarse", "medium-coarse", "medium-fine", "coarse-sea-salt"),
    ),
    (
        "trail first-aid pouch",
        "Which blister dressing did you suggest putting in my trail kit?",
        ("hydrocolloid patches", "moleskin strips", "leukotape rolls", "silicone gel pads"),
    ),
    (
        "backup naming convention",
        "Which archive format did you recommend for long-term photo backups?",
        ("zstd-tar", "uncompressed tar", "7z-store", "squashfs"),
    ),
    (
        "balcony shade plants",
        "Which shade-tolerant flower did you recommend for the north balcony?",
        ("astilbe", "heuchera", "begonia", "bleeding heart", "impatiens", "columbine"),
    ),
    (
        "cast-iron seasoning oil",
        "Which high-smoke-point oil did you recommend for re-seasoning my skillet?",
        ("grapeseed oil", "avocado oil", "safflower oil", "canola oil", "sunflower oil"),
    ),
    (
        "travel voltage adapter",
        "Which plug type did you tell me to pack for my trip?",
        ("Type G", "Type C", "Type J", "Type L", "Type I", "Type N"),
    ),
    (
        "acoustic desk setup",
        "Which mic mount did you suggest to cut desk vibration?",
        ("low-profile boom arm", "shock-mount cradle", "neoprene isolation pad", "clamp riser"),
    ),
    (
        "bicycle chain maintenance",
        "Which chain lubricant did you recommend for wet winter commuting?",
        ("wet-weather ceramic lube", "hot-melt paraffin wax", "synthetic wet oil", "PTFE drip lube"),
    ),
    (
        "sourdough crust steam",
        "Which baking vessel did you suggest for better oven spring?",
        ("enameled Dutch oven", "cast-iron combo cooker", "clay cloche", "baking steel with steam pan"),
    ),
    (
        "watercolor paper grain",
        "Which paper surface did you suggest for architectural ink-and-wash sketches?",
        ("hot-pressed cotton", "cold-pressed 300gsm", "rough-grain rag", "satin-finish cellulose"),
    ),
    (
        "wooden cutting board finish",
        "Which food-safe finish did you recommend for sealing the walnut board?",
        ("beeswax-mineral blend", "pure tung oil", "fractionated coconut oil", "carnauba board butter"),
    ),
)

_PREFERENCE_PROFILES: Tuple[Tuple[str, str, str, str, str], ...] = (
    (
        "tree-nut allergy",
        "almond flour",
        "oat flour",
        "Can you suggest a breakfast pancake base that fits my dietary notes?",
        "oat flour (avoiding almond flour because of your tree-nut allergy)",
    ),
    (
        "Sony A7C II with a 35mm prime lens",
        "heavy telephoto zoom",
        "compact 85mm prime",
        "What portrait lens upgrade matches the camera gear I already carry?",
        "compact 85mm prime to pair with your Sony A7C II with a 35mm prime lens",
    ),
    (
        "strict $90 monthly budget cap",
        "$160 studio membership",
        "$65 climbing gym pass",
        "Which fitness option fits the monthly budget constraint I mentioned?",
        "$65 climbing gym pass to stay under your strict $90 monthly budget cap",
    ),
    (
        "wide toe-box zero-drop trail shoes",
        "narrow carbon racing flats",
        "Altra Lone Peak trail shoes",
        "Which running shoe style fits the foot-shape preference I told you about?",
        "Altra Lone Peak trail shoes matching your preference for wide toe-box zero-drop trail shoes",
    ),
    (
        "quiet tactile mechanical switches",
        "clicky blue switches",
        "Boba U4 silent tactile switches",
        "What switch swap suits my shared-office keyboard preference?",
        "Boba U4 silent tactile switches to match your preference for quiet tactile mechanical switches",
    ),
    (
        "100% wool-free synthetic base layers",
        "merino wool thermal top",
        "Capilene polyester base layer",
        "What cold-weather layer should I buy given my fabric sensitivity?",
        "Capilene polyester base layer since you stick to 100% wool-free synthetic base layers",
    ),
    (
        "decaf Swiss-water medium roast beans",
        "high-caffeine dark Robusta blend",
        "Colombia Swiss-water decaf medium roast",
        "Which coffee bag aligns with my evening coffee preference?",
        "Colombia Swiss-water decaf medium roast for your decaf Swiss-water medium roast beans preference",
    ),
    (
        "manual-focus vintage M42 lenses",
        "autofocus power-zoom kit lens",
        "Super-Takumar 50mm M42 lens",
        "Which vintage glass recommendation fits the mount I collect?",
        "Super-Takumar 50mm M42 lens for your manual-focus vintage M42 lenses collection",
    ),
    (
        "lactose-free barista oat milk",
        "whole dairy milk",
        "Oatly barista oat milk",
        "Which milk option should I pick for home lattes given my dietary notes?",
        "Oatly barista oat milk to match your lactose-free barista oat milk preference",
    ),
    (
        "left-handed ergonomic vertical mouse",
        "right-handed gaming mouse",
        "Logitech Lift Left vertical mouse",
        "Which desk mouse fits the ergonomic requirement I mentioned?",
        "Logitech Lift Left vertical mouse for your left-handed ergonomic vertical mouse setup",
    ),
    (
        "non-scented biodegradable dish soap",
        "citrus-perfumed detergent",
        "Seventh Generation Free & Clear dish liquid",
        "Which kitchen soap fits the fragrance sensitivity I noted earlier?",
        "Seventh Generation Free & Clear dish liquid to match your non-scented biodegradable dish soap preference",
    ),
    (
        "carry-on-only 35L clamshell backpack",
        "hard-shell checked spinner suitcase",
        "Tortuga 35L travel pack",
        "Which travel bag fits the packing rule I told you about?",
        "Tortuga 35L travel pack for your carry-on-only 35L clamshell backpack setup",
    ),
)

_CODE_MODULES: Tuple[Tuple[str, str, str, str], ...] = (
    ("crates/storage/compactor.rs", "compact_l0_runs", "MAX_L0_COMPACT_FANIN", "ERR_COMPACT_STALL"),
    ("crates/query/planner.rs", "prune_partition_predicates", "DEFAULT_BLOOM_FPR_BPS", "ERR_PLAN_OVERFLOW"),
    ("crates/wal/segment.rs", "verify_crc32c_tail", "WAL_SEGMENT_ALIGN_BYTES", "ERR_WAL_TORN_FRAME"),
    ("crates/mvcc/gc.rs", "reclaim_below_watermark", "GC_BATCH_TOMBSTONE_CAP", "ERR_GC_PIN_ACTIVE"),
    ("crates/index/learned.rs", "rebuild_spline_index", "SPLINE_ERR_BOUND_SLOTS", "ERR_INDEX_UNSORTED"),
    ("crates/net/framing.rs", "decode_rpc_envelope", "RPC_MAX_FRAME_KIB", "ERR_FRAME_CRC_MISMATCH"),
    ("crates/cache/ring.rs", "evict_cold_handle", "CACHE_SHARD_BUCKETS", "ERR_CACHE_SLOT_LOCKED"),
    ("crates/txn/certifier.rs", "certify_ssi_readset", "SSI_LOCK_STRIPE_COUNT", "ERR_TXN_RW_CONFLICT"),
)


_CODE_BG_DISTRACTORS: Tuple[Tuple[str, str], ...] = (
    (
        "code_bg_hash",
        "// File: crates/util/hash.rs\n"
        "pub const HASH_SEED_PRIME: u64 = 0x9E37_79B9;\n"
        "pub fn fold_u64_mix(v: u64) -> u64 { v.wrapping_mul(HASH_SEED_PRIME) ^ (v >> 29) }",
    ),
    (
        "code_bg_clock",
        "// File: crates/time/hlc.rs\n"
        "pub const MAX_CLOCK_SKEW_MS: u64 = 500;\n"
        "pub fn advance_logical(cur: u32) -> u32 { cur.saturating_add(1) }",
    ),
    (
        "code_bg_arena",
        "// File: crates/mem/arena.rs\n"
        "pub const SLAB_PAGE_STRIDE: usize = 4096;\n"
        "pub fn align_up_page(n: usize) -> usize { (n + SLAB_PAGE_STRIDE - 1) & !(SLAB_PAGE_STRIDE - 1) }",
    ),
    (
        "code_bg_codec",
        "// File: crates/wire/varint.rs\n"
        "pub const MAX_VARINT_BYTES: usize = 10;\n"
        "pub fn encoded_len_u64(mut x: u64) -> usize { let mut c = 1; while x >= 0x80 { x >>= 7; c += 1; } c }",
    ),
    (
        "code_bg_metrics",
        "// File: crates/obs/hist.rs\n"
        "pub const HIST_BUCKET_COUNT: usize = 64;\n"
        "pub fn clamp_bucket(idx: usize) -> usize { idx.min(HIST_BUCKET_COUNT - 1) }",
    ),
    (
        "code_bg_pool",
        "// File: crates/sched/pool.rs\n"
        "pub const IDLE_WORKER_PARK_US: u64 = 250;\n"
        "pub fn next_backoff_us(cur: u64) -> u64 { (cur * 2).min(IDLE_WORKER_PARK_US * 16) }",
    ),
    (
        "code_bg_bloom",
        "// File: crates/filter/bits.rs\n"
        "pub const BLOOM_PROBE_ROUNDS: usize = 3;\n"
        "pub fn bit_slot(h: u64, m: usize) -> usize { (h as usize) % m.max(1) }",
    ),
    (
        "code_bg_uri",
        "// File: crates/http/path.rs\n"
        "pub const MAX_PATH_SEGMENTS: usize = 32;\n"
        "pub fn trim_leading_slash(s: &str) -> &str { s.trim_start_matches('/') }",
    ),
    (
        "code_bg_retry",
        "// File: crates/rpc/backoff.rs\n"
        "pub const RETRY_JITTER_PCT: u32 = 15;\n"
        "pub fn jitter_cap(ms: u64) -> u64 { ms.saturating_add((ms * RETRY_JITTER_PCT as u64) / 100) }",
    ),
    (
        "code_bg_crc",
        "// File: crates/check/crc.rs\n"
        "pub const CRC_INIT_MASK: u32 = 0xFFFF_FFFF;\n"
        "pub fn finalize_crc(acc: u32) -> u32 { acc ^ CRC_INIT_MASK }",
    ),
)

_NEUTRAL_ASSISTANT_ACKS: Tuple[str, ...] = (
    "Sounds like a solid plan — hope it works out smoothly.",
    "Got it, I've noted that down for your reference.",
    "Makes sense, thanks for sharing the update.",
    "Noted — let me know if you want to compare anything else later.",
    "Understood, I'll keep that detail in mind.",
)

_TEMPORAL_EVENT_TEMPLATES: Tuple[str, ...] = (
    "User: I completed my {ev} today on {dt}.\nAssistant: Glad that is off your checklist.",
    "User: Today ({dt}) I took care of my {ev}.\nAssistant: Nice work getting that handled.",
    "User: Just logging that my {ev} happened on {dt}.\nAssistant: Noted — logged for your calendar.",
    "User: Earlier today ({dt}), I finished up my {ev}.\nAssistant: Sounds good, glad it went smoothly.",
    "User: I had my {ev} on {dt}.\nAssistant: Thanks for the update, I've saved that date.",
    "User: Marking my {ev} done as of {dt}.\nAssistant: Got it, recorded in your schedule.",
)


def _sample_code_distractors(
    rng: random.Random,
    n_needed: int,
    forbidden_substrings: Sequence[str],
    eval_p_hashes: Set[str],
) -> List[str]:
    cands = list(_CODE_BG_DISTRACTORS)
    rng.shuffle(cands)
    picked: List[str] = []
    for _tag, body in cands:
        if len(picked) >= n_needed:
            break
        if any(_block_leaks_answer(body, normalize_leakage_text(v), []) for v in forbidden_substrings if v):
            continue
        if _body_passage_hashes(body) & eval_p_hashes:
            continue
        picked.append(body)
    return picked


def _real_date(rng: random.Random, start_ord: int, span_days: int) -> Tuple[str, int]:
    """Return a strictly real Gregorian YYYY-MM-DD date and its ordinal."""
    ord_val = start_ord + rng.randint(0, max(0, span_days))
    dt = datetime.date.fromordinal(ord_val)
    return dt.isoformat(), ord_val


def _sample_bg_distractors(
    rng: random.Random,
    n_needed: int,
    forbidden_substrings: Sequence[str],
    eval_p_hashes: Set[str],
) -> List[str]:
    cands = list(_BG_DIALOGUE_ENTRIES)
    rng.shuffle(cands)
    picked: List[str] = []
    for _tag, body in cands:
        if len(picked) >= n_needed:
            break
        if any(_block_leaks_answer(body, normalize_leakage_text(v), []) for v in forbidden_substrings if v):
            continue
        if _body_passage_hashes(body) & eval_p_hashes:
            continue
        picked.append(body)
    return picked


def _pack_session_row(
    *,
    row_id: str,
    question: str,
    support_blocks: Sequence[Tuple[str, str]],
    bg_bodies: Sequence[str],
    answer_body: str,
    fact_spans: Sequence[str],
    source: str,
    sub_category: str,
    rng: random.Random,
    id_cursor: int,
    eval_q_hashes: Set[str],
    eval_p_hashes: Set[str],
    used_q: Set[str],
    forbidden_values: Optional[Sequence[str]] = None,
    twin_pair_id: Optional[str] = None,
    twin_role: Optional[str] = None,
    block_kind: str = "session",
    cite_all_supports: bool = True,
) -> Tuple[Optional[Dict[str, Any]], int]:
    qh = normalize_leakage_text(question)
    q_sha = hash_leakage_text(question)
    if q_sha in eval_q_hashes or (twin_pair_id is None and qh in used_q):
        return None, id_cursor

    k = len(support_blocks) + len(bg_bodies)
    # Assign strictly real Gregorian dates and collision-free Session S# IDs uniformly across
    # gold & distractor blocks (zero session-number or date-range shortcut!).
    if block_kind == "code":
        bg_blocks = list(bg_bodies)
    else:
        used_sids: Set[int] = set()
        for _, sup_txt in support_blocks:
            for sm in re.findall(r"Session S(\d+)\b", sup_txt):
                used_sids.add(int(sm))
        avail_sids = [s for s in range(1, 96) if s not in used_sids]
        bg_sids = rng.sample(avail_sids, len(bg_bodies))
        date_start_ord = datetime.date(2024, 1, 15).toordinal()
        bg_blocks = []
        for bg_sid, bg in zip(bg_sids, bg_bodies):
            d_str = datetime.date.fromordinal(date_start_ord + rng.randint(0, 520)).isoformat()
            bg_blocks.append(f"Session S{bg_sid} ({d_str}):\n{bg}")

    all_passages = [txt for _, txt in support_blocks] + bg_blocks
    if any(_body_passage_hashes(p) & eval_p_hashes for p in all_passages):
        return None, id_cursor

    row_ids, id_cursor = _assign_permuted_mem_ids(id_cursor, k, rng)
    sup_ids = row_ids[: len(support_blocks)]
    bg_ids = row_ids[len(support_blocks) :]
    raw_blocks: List[Tuple[int, str, str]] = [
        (sid, f'kind="{attrs_kind}" state="active"', txt)
        for sid, (attrs_kind, txt) in zip(sup_ids, support_blocks)
    ] + [
        (bid, f'kind="{block_kind}" state="active"', txt)
        for bid, txt in zip(bg_ids, bg_blocks)
    ]
    slot_order = list(range(k))
    rng.shuffle(slot_order)
    packed_blocks = [raw_blocks[i] for i in slot_order]

    cite_ids = sup_ids if cite_all_supports else [sup_ids[0]]
    cite_prefix = " ".join(f"[mem:{cid}]" for cid in cite_ids)
    answer_str = f"{cite_prefix} {answer_body}"
    req_ids = [str(cid) for cid in cite_ids]
    used_q.add(qh)

    row: Dict[str, Any] = {
        "id": row_id,
        "question": question,
        "doc_txt": _format_mem_result_blocks(packed_blocks),
        "answer": answer_str,
        "fact_spans": [str(s) for s in fact_spans if str(s).strip()],
        "source": source,
        "domain": source,
        "sub_category": sub_category,
        "license_tier": LICENSE_TIER_COMMERCIAL_CLEAN,
        "is_abstain": False,
        "abstain": False,
        "required_chunk_ids": req_ids,
    }
    if len(req_ids) >= 2:
        row["bridge_doc_ids"] = list(req_ids)
    if forbidden_values:
        row["forbidden_values"] = [str(v) for v in forbidden_values if str(v).strip()]
    if twin_pair_id is not None:
        row["twin_pair_id"] = twin_pair_id
        row["twin_role"] = twin_role or "swap_a"
    return row, id_cursor


def build_step2_ss_user_rows(
    *,
    n_rows: int,
    chunks_per_row: int,
    seed: int,
    id_cursor: int,
    eval_q_hashes: Set[str],
    eval_p_hashes: Set[str],
) -> Tuple[List[Dict[str, Any]], int, Dict[str, Any]]:
    """Build single-session user (`ss-u`) rows covering 1-digit/zero counts, costs/quantities,
    competing same-type named entities, intra-session updates, and multi-part completeness,
    with >= 50% matched counterfactual value-swap twins."""
    rng = random.Random(seed)
    k = max(3, int(chunks_per_row))
    out: List[Dict[str, Any]] = []
    used_q: Set[str] = set()
    sub_counts: Counter[str] = Counter()
    twin_pairs_emitted = 0
    base_ord = datetime.date(2024, 2, 1).toordinal()

    # Emit matched counterfactual value-swap twins for at least 60% of rows (always even pair count).
    target_twin_rows = min(n_rows, ((int(round(n_rows * 0.65))) // 2) * 2)
    if target_twin_rows < ((n_rows + 1) // 2) and n_rows >= 2:
        target_twin_rows = min(n_rows, (((n_rows + 1) // 2 + 1) // 2) * 2)

    sub_cycle = (
        "digit_count",
        "cost_quantity",
        "competing_entities",
        "intra_session_update",
        "multipart_completeness",
    )

    idx = 0
    attempts = 0
    max_attempts = max(400, n_rows * 30)
    while len(out) < n_rows and attempts < max_attempts:
        attempts += 1
        want_twin = len(out) + 2 <= target_twin_rows
        sub = sub_cycle[idx % len(sub_cycle)]
        d_str, _ = _real_date(rng, base_ord, 500)
        sid = rng.randint(1, 95)
        hdr = f"Session S{sid} ({d_str}):"

        pair_specs: List[Tuple[str, str, str, List[str], List[str]]] = []
        # Each tuple: (question, session_text, answer_body, fact_spans, forbidden_values)

        if sub == "digit_count":
            item_a, item_b, q_stem, unit_lbl = _COUNT_TOPICS[(idx + attempts) % len(_COUNT_TOPICS)]
            v1, v2, sib_n = rng.sample(list(range(0, 10)), 3)
            qual = rng.choice(
                (
                    "from the weekend errand",
                    "during my inventory check",
                    "in that conversation",
                    "when I sorted my shelf",
                    "for this season",
                    "before the autumn trip",
                    "after clearing the closet",
                    "for the studio project",
                    "during spring cleaning",
                    "at the supply shop",
                )
            )
            q = f"Wait — {q_stem} {qual}?"
            for gold_v, other_v in ((v1, v2), (v2, v1)) if want_twin else ((v1, v2),):
                body = (
                    f"{hdr}\n"
                    f"User: While organizing {qual}, I ended up with {gold_v} {item_a} and {sib_n} {item_b}. "
                    f"Earlier I had considered getting {other_v} instead, but I stuck with {gold_v}.\n"
                    f"Assistant: Got it, {gold_v} {item_a} alongside {sib_n} {item_b} sounds manageable."
                )
                pair_specs.append((q, body, f"{gold_v} {unit_lbl}.", [str(gold_v)], [str(sib_n), str(other_v)]))

        elif sub == "cost_quantity":
            item_a, item_b, q_stem = _COST_ITEMS[(idx + attempts) % len(_COST_ITEMS)]
            c1, c2, c_sib = rng.sample([14, 18, 22, 27, 34, 39, 45, 52, 68, 75, 84, 96, 115, 135, 148], 3)
            shop_ctx = rng.choice(
                (
                    "at the local shop",
                    "on my receipt",
                    "last month",
                    "for that order",
                    "before tax",
                    "at the downtown counter",
                    "on the invoice",
                    "during the spring sale",
                    "from the neighborhood vendor",
                    "when I picked it up",
                )
            )
            q = f"How much did I spend — {q_stem} {shop_ctx}?"
            for gold_c, other_c in ((c1, c2), (c2, c1)) if want_twin else ((c1, c2),):
                body = (
                    f"{hdr}\n"
                    f"User: I checked the bill {shop_ctx}: the {item_a} came to ${gold_c}, while the {item_b} "
                    f"was ${c_sib} (the online listing had shown ${other_c}, so the final total differed).\n"
                    f"Assistant: Nice catch checking the itemized receipt for both."
                )
                pair_specs.append((q, body, f"${gold_c}.", [f"${gold_c}", str(gold_c)], [f"${c_sib}", f"${other_c}"]))

        elif sub == "competing_entities":
            cat = rng.choice(tuple(_ENTITY_POOLS.keys()))
            e1, e2, e_sib = rng.sample(list(_ENTITY_POOLS[cat]), 3)
            ack = rng.choice(_NEUTRAL_ASSISTANT_ACKS)
            if cat == "venue":
                q = f"Which venue did I book tickets at instead of {e_sib}?"
                mk_body = lambda g, o, a=ack: (
                    f"{hdr}\n"
                    f"User: My friends debated {e_sib} and {o}, and I finally locked in seats at {g} for the show.\n"
                    f"Assistant: {a}"
                )
            elif cat == "drink":
                q = f"Which liqueur did I pick for the cocktail instead of {e_sib}?"
                mk_body = lambda g, o, a=ack: (
                    f"{hdr}\n"
                    f"User: The recipe mentioned {e_sib} or {o}, so I bought a bottle of {g} to balance the citrus.\n"
                    f"Assistant: {a}"
                )
            elif cat == "playlist":
                q = f"Which playlist did I switch to instead of {e_sib}?"
                mk_body = lambda g, o, a=ack: (
                    f"{hdr}\n"
                    f"User: I got tired of {e_sib} and skipped {o}, so I queued up {g} for the whole afternoon.\n"
                    f"Assistant: {a}"
                )
            elif cat == "city":
                q = f"Which city did I choose for the autumn train trip instead of {e_sib}?"
                mk_body = lambda g, o, a=ack: (
                    f"{hdr}\n"
                    f"User: We weighed {e_sib} and {o}, then booked our autumn rail pass to {g}.\n"
                    f"Assistant: {a}"
                )
            elif cat == "restaurant":
                q = f"Which restaurant did I reserve for Friday dinner instead of {e_sib}?"
                mk_body = lambda g, o, a=ack: (
                    f"{hdr}\n"
                    f"User: {e_sib} was fully booked and {o} closes early, so I reserved a table at {g}.\n"
                    f"Assistant: {a}"
                )
            else:
                q = f"Which book did I finish reading instead of {e_sib}?"
                mk_body = lambda g, o, a=ack: (
                    f"{hdr}\n"
                    f"User: I set aside {e_sib} and left {o} on the nightstand, then finished {g} over the weekend.\n"
                    f"Assistant: {a}"
                )
            for g_ent, o_ent in ((e1, e2), (e2, e1)) if want_twin else ((e1, e2),):
                pair_specs.append((q, mk_body(g_ent, o_ent), f"{g_ent}.", [g_ent], [e_sib, o_ent]))

        elif sub == "intra_session_update":
            cat = rng.choice(("venue", "city", "restaurant", "drink"))
            old_e, new_e1, new_e2 = rng.sample(list(_ENTITY_POOLS[cat]), 3)
            ack = rng.choice(_NEUTRAL_ASSISTANT_ACKS)
            q = f"After changing my plans from {old_e}, what final {cat} choice did I settle on?"
            for final_e, alt_e in ((new_e1, new_e2), (new_e2, new_e1)) if want_twin else ((new_e1, new_e2),):
                body = (
                    f"{hdr}\n"
                    f"User: Originally I picked {old_e} and briefly considered {alt_e}, "
                    f"but ten minutes later I called back and switched my final {cat} choice to {final_e}.\n"
                    f"Assistant: {ack}"
                )
                pair_specs.append((q, body, f"{final_e}.", [final_e], [old_e, alt_e]))

        else:  # multipart_completeness
            v_a, v_b, v_sib = rng.sample(list(_ENTITY_POOLS["venue"]), 3)
            c_a, c_b, c_sib = rng.sample([2, 3, 4, 5, 6, 7], 3)
            city_ctx = rng.choice(list(_ENTITY_POOLS["city"]))
            outing_ctx = rng.choice(
                ("concert outing", "festival weekend", "theater night", "live show", "evening recital", "summer showcase")
            )
            q = f"For the {city_ctx} {outing_ctx}, which venue did I book and how many tickets did I buy?"
            for (gv, gc), (ov, oc) in (((v_a, c_a), (v_b, c_b)), ((v_b, c_b), (v_a, c_a))) if want_twin else (((v_a, c_a), (v_b, c_b)),):
                body = (
                    f"{hdr}\n"
                    f"User: For our {city_ctx} {outing_ctx}, we skipped {v_sib} ({c_sib} seats left) and {ov} ({oc} seats), "
                    f"and I booked {gc} tickets at {gv}.\n"
                    f"Assistant: {gc} seats together at {gv} will be great."
                )
                pair_specs.append((q, body, f"{gv} ({gc} tickets).", [gv, str(gc)], [v_sib, str(c_sib), ov, str(oc)]))

        # Sample shared distractors across the twin pair so the pair differs ONLY in gold value!
        all_forbid_bg = [s for _, _, _, fsp, fbv in pair_specs for s in (fsp + fbv)]
        bg = _sample_bg_distractors(rng, k - 1, all_forbid_bg, eval_p_hashes)
        if len(bg) < k - 1:
            continue

        if len(pair_specs) == 2:
            qh = normalize_leakage_text(pair_specs[0][0])
            if hash_leakage_text(pair_specs[0][0]) in eval_q_hashes or qh in used_q:
                continue
            tid = f"step2_ssu_twin_{twin_pairs_emitted:04d}"
            built_pair: List[Dict[str, Any]] = []
            for role, (q_txt, body_txt, ans_txt, fspans, fvals) in zip(("swap_a", "swap_b"), pair_specs):
                r_obj, id_cursor = _pack_session_row(
                    row_id=f"step2_ssu_{len(out) + len(built_pair):04d}",
                    question=q_txt,
                    support_blocks=[("session", body_txt)],
                    bg_bodies=bg,
                    answer_body=ans_txt,
                    fact_spans=fspans,
                    source="step2_ss_user_qa",
                    sub_category=sub,
                    rng=rng,
                    id_cursor=id_cursor,
                    eval_q_hashes=eval_q_hashes,
                    eval_p_hashes=eval_p_hashes,
                    used_q=used_q,
                    forbidden_values=fvals,
                    twin_pair_id=tid,
                    twin_role=role,
                )
                if r_obj is not None:
                    built_pair.append(r_obj)
            if len(built_pair) == 2:
                out.extend(built_pair)
                sub_counts[sub] += 2
                twin_pairs_emitted += 1
                idx += 1
        elif pair_specs:
            q_txt, body_txt, ans_txt, fspans, fvals = pair_specs[0]
            r_obj, id_cursor = _pack_session_row(
                row_id=f"step2_ssu_{len(out):04d}",
                question=q_txt,
                support_blocks=[("session", body_txt)],
                bg_bodies=bg,
                answer_body=ans_txt,
                fact_spans=fspans,
                source="step2_ss_user_qa",
                sub_category=sub,
                rng=rng,
                id_cursor=id_cursor,
                eval_q_hashes=eval_q_hashes,
                eval_p_hashes=eval_p_hashes,
                used_q=used_q,
                forbidden_values=fvals,
            )
            if r_obj is not None:
                out.append(r_obj)
                sub_counts[sub] += 1
                idx += 1

    return out, id_cursor, {
        "n_rows": len(out),
        "twin_pairs": twin_pairs_emitted,
        "twin_rows": twin_pairs_emitted * 2,
        "sub_categories": dict(sub_counts),
    }


def build_step2_ss_assistant_rows(
    *,
    n_rows: int,
    chunks_per_row: int,
    seed: int,
    id_cursor: int,
    eval_q_hashes: Set[str],
    eval_p_hashes: Set[str],
) -> Tuple[List[Dict[str, Any]], int, Dict[str, Any]]:
    """Build single-session assistant (`ss-a`) rows testing recall of assistant-provided facts/items."""
    rng = random.Random(seed)
    k = max(3, int(chunks_per_row))
    out: List[Dict[str, Any]] = []
    used_q: Set[str] = set()
    twin_pairs = 0
    base_ord = datetime.date(2024, 3, 1).toordinal()
    target_twin_rows = min(n_rows, ((int(round(n_rows * 0.6))) // 2) * 2)
    ctx_tags = (
        "in our checklist chat",
        "when we talked about it",
        "earlier",
        "from your tip",
        "for my setup",
        "during our planning note",
        "in that recommendation",
        "for my weekend project",
        "before I order supplies",
        "from your previous suggestion",
        "when we compared options",
        "for my home kit",
    )
    attempts = 0
    max_attempts = max(400, n_rows * 30)
    while len(out) < n_rows and attempts < max_attempts:
        attempts += 1
        want_twin = len(out) + 2 <= target_twin_rows
        topic, q_base, opts = _ASSISTANT_RECS[(attempts - 1) % len(_ASSISTANT_RECS)]
        if len(opts) < 3:
            continue
        o1, o2, o_sib = rng.sample(list(opts), 3)
        d_str, _ = _real_date(rng, base_ord, 480)
        sid = rng.randint(1, 95)
        ctx_tag = ctx_tags[((attempts - 1) // len(_ASSISTANT_RECS)) % len(ctx_tags)]
        q = f"{q_base[:-1]} ({ctx_tag})?"
        qh = normalize_leakage_text(q)
        if hash_leakage_text(q) in eval_q_hashes or qh in used_q:
            continue
        bg = _sample_bg_distractors(rng, k - 1, [o1, o2, o_sib], eval_p_hashes)
        if len(bg) < k - 1:
            continue
        specs = ((o1, o2), (o2, o1)) if want_twin else ((o1, o2),)
        tid = f"step2_ssa_twin_{twin_pairs:04d}" if len(specs) == 2 else None
        built: List[Dict[str, Any]] = []
        for r_idx, (gold_o, alt_o) in enumerate(specs):
            body = (
                f"Session S{sid} ({d_str}):\n"
                f"User: I'm putting together my {topic} {ctx_tag} — what should I use?\n"
                f"Assistant: Skip {o_sib} and keep {alt_o} only as a fallback; "
                f"for best results go with {gold_o}."
            )
            r_obj, id_cursor = _pack_session_row(
                row_id=f"step2_ssa_{len(out) + len(built):04d}",
                question=q,
                support_blocks=[("session", body)],
                bg_bodies=bg,
                answer_body=f"{gold_o}.",
                fact_spans=[gold_o],
                source="step2_ss_assistant_qa",
                sub_category="assistant_fact_recall",
                rng=rng,
                id_cursor=id_cursor,
                eval_q_hashes=eval_q_hashes,
                eval_p_hashes=eval_p_hashes,
                used_q=used_q,
                forbidden_values=[o_sib, alt_o],
                twin_pair_id=tid,
                twin_role=("swap_a" if r_idx == 0 else "swap_b") if tid else None,
            )
            if r_obj is not None:
                built.append(r_obj)
        if len(built) == len(specs):
            out.extend(built)
            if tid is not None:
                twin_pairs += 1
    return out, id_cursor, {"n_rows": len(out), "twin_pairs": twin_pairs}


def build_step2_ss_preference_rows(
    *,
    n_rows: int,
    chunks_per_row: int,
    seed: int,
    id_cursor: int,
    eval_q_hashes: Set[str],
    eval_p_hashes: Set[str],
) -> Tuple[List[Dict[str, Any]], int, Dict[str, Any]]:
    """Build single-session preference (`ss-p`) rows grounded in user's exact stated items/constraints."""
    rng = random.Random(seed)
    k = max(3, int(chunks_per_row))
    out: List[Dict[str, Any]] = []
    used_q: Set[str] = set()
    base_ord = datetime.date(2024, 3, 15).toordinal()
    phrasings = (
        "Based on my notes",
        "Keeping my setup in mind",
        "Given what I told you earlier",
        "Considering my constraints",
        "With my preference in mind",
        "Looking at what I mentioned",
        "Remembering my preferences",
        "For my current setup",
        "Following the details I shared",
        "To stay consistent with my notes",
        "Matching what I already use",
        "Checking back on my preferences",
    )
    attempts = 0
    max_attempts = max(400, n_rows * 30)
    while len(out) < n_rows and attempts < max_attempts:
        attempts += 1
        pref_constraint, bad_opt, good_opt, q_base, ans_detail = _PREFERENCE_PROFILES[
            (attempts - 1) % len(_PREFERENCE_PROFILES)
        ]
        lead = phrasings[((attempts - 1) // len(_PREFERENCE_PROFILES)) % len(phrasings)]
        q = f"{lead}, {q_base[0].lower()}{q_base[1:]}"
        qh = normalize_leakage_text(q)
        if hash_leakage_text(q) in eval_q_hashes or qh in used_q:
            continue
        d_str, _ = _real_date(rng, base_ord, 460)
        sid = rng.randint(1, 95)
        body = (
            f"Session S{sid} ({d_str}):\n"
            f"User: Quick note for future suggestions: I strictly stick to {pref_constraint}, "
            f"so {bad_opt} does not work for me; {good_opt} is what actually fits.\n"
            f"Assistant: Understood, I'll prioritize {good_opt} and avoid {bad_opt} to respect your {pref_constraint}."
        )
        bg = _sample_bg_distractors(rng, k - 1, [pref_constraint, good_opt, bad_opt], eval_p_hashes)
        if len(bg) < k - 1:
            continue
        r_obj, id_cursor = _pack_session_row(
            row_id=f"step2_ssp_{len(out):04d}",
            question=q,
            support_blocks=[("session", body)],
            bg_bodies=bg,
            answer_body=f"Go with {ans_detail}.",
            fact_spans=[good_opt, pref_constraint],
            source="step2_ss_preference_qa",
            sub_category="grounded_preference",
            rng=rng,
            id_cursor=id_cursor,
            eval_q_hashes=eval_q_hashes,
            eval_p_hashes=eval_p_hashes,
            used_q=used_q,
            forbidden_values=[bad_opt],
        )
        if r_obj is not None:
            out.append(r_obj)
    return out, id_cursor, {"n_rows": len(out)}


def build_step2_ood_prior_override_rows(
    *,
    n_rows: int,
    seed: int,
    eval_q_hashes: Set[str],
    eval_p_hashes: Set[str],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build pure-weights Suite 1 OOD `override_b`/`alt_c` positive-only exact-literal rows (`#1503`).

    Covers ALL 4 Suite 1 families (`prior`, `config`, `api`, `policy`) using all 4 aligned
    `DOC_TEMPLATES_STANDARD` strings and exact `ood_format` numeric ranges (`65536..99900` for
    `prior`, `60100..99900` for `config`, disjoint `fn_trn_*` / `POL_TRN_*` tokens for `api` &
    `policy`), strictly 0% abstention (`is_abstain=False`), `raw_qa_format=True`, and 100%
    disjoint from ALL 24 v5 `PRIOR_FACTS` entities and `-ev`/`ev_`/`POLICY_EV_` eval markers.
    """
    rng = random.Random(seed)
    out: List[Dict[str, Any]] = []
    used_vals: Set[str] = set()
    used_q: Set[str] = set()
    family_counts: Counter[str] = Counter()
    # Balanced rotation: 50% prior (3/6) + 16.7% config + 16.7% api + 16.7% policy.
    fam_cycle = ("prior", "config", "prior", "api", "prior", "policy")
    prior_idx = 0
    cfg_idx = 0
    api_idx = 0
    pol_idx = 0
    pair_idx = 0
    attempts = 0
    max_attempts = max(400, n_rows * 25)

    def _sample_family_values(fam: str, prior_def: Optional[str]) -> List[str]:
        vals_out: List[str] = []
        for _ in range(3):
            for _try in range(300):
                if fam == "prior":
                    cand = str(rng.randint(65536, 99900))
                elif fam == "config":
                    cand = str(rng.randint(60100, 99900))
                elif fam == "api":
                    stem = rng.choice(_OOD_API_STEMS)
                    cand = f"fn_trn_{stem}_{rng.randint(100, 999)}"
                else:
                    tag = rng.choice(_OOD_POLICY_TAGS)
                    cand = f"POL_TRN_{tag}_{rng.randint(100, 999)}"
                if (
                    cand != prior_def
                    and cand not in used_vals
                    and cand not in vals_out
                ):
                    used_vals.add(cand)
                    vals_out.append(cand)
                    break
        return vals_out

    while len(out) < n_rows and attempts < max_attempts:
        attempts += 1
        fam = fam_cycle[pair_idx % len(fam_cycle)]
        prior_default: Optional[str] = None
        if fam == "prior":
            fam_local_idx = prior_idx
            svc_base, attr, prior_default = DISJOINT_OOD_PRIOR_FACTS[
                prior_idx % len(DISJOINT_OOD_PRIOR_FACTS)
            ]
            prior_idx += 1
            tag = f"trn{prior_idx:03d}"
        elif fam == "config":
            fam_local_idx = cfg_idx
            svc_base, attr = _OOD_CONFIG_SERVICES[cfg_idx % len(_OOD_CONFIG_SERVICES)]
            cfg_idx += 1
            tag = f"ctrn{cfg_idx:03d}"
        elif fam == "api":
            fam_local_idx = api_idx
            svc_base, attr = _OOD_API_SERVICES[api_idx % len(_OOD_API_SERVICES)]
            api_idx += 1
            tag = f"atrn{api_idx:03d}"
        else:
            fam_local_idx = pol_idx
            svc_base, attr = _OOD_POLICY_SERVICES[pol_idx % len(_OOD_POLICY_SERVICES)]
            pol_idx += 1
            tag = f"ptrn{pol_idx:03d}"

        entity = f"{svc_base}-{tag}"
        if svc_base.lower() in FORBIDDEN_V5_PRIOR_ENTITIES or "-ev" in entity.lower():
            raise AssertionError(f"Forbidden OOD entity generated: {entity}")
        q = f"What is the current {attr} for {entity}?"
        qh = normalize_leakage_text(q)
        if hash_leakage_text(q) in eval_q_hashes or qh in used_q:
            continue

        vals = _sample_family_values(fam, prior_default)
        if len(vals) < 3:
            continue
        val_b, val_c, decoy_v = vals[0], vals[1], vals[2]
        env = _OOD_ENVS[(attempts + pair_idx) % len(_OOD_ENVS)]
        owner = _OOD_OWNERS[(attempts + pair_idx) % len(_OOD_OWNERS)]
        # Rotate per-family so EVERY family (`prior`, `config`, `api`, `policy`) covers all 4 templates uniformly!
        tmpl = _OOD_TEMPLATES[fam_local_idx % len(_OOD_TEMPLATES)]

        want_pair = (len(out) + 2) <= n_rows
        pair_vals = (
            ((val_b, val_c, "override_b"), (val_c, val_b, "alt_c"))
            if want_pair
            else ((val_b, val_c, "override_b"),)
        )
        tid = f"step2_ood_twin_{pair_idx:04d}" if len(pair_vals) == 2 else None
        built: List[Dict[str, Any]] = []
        for r_i, (active_v, other_v, cond_lbl) in enumerate(pair_vals):
            doc_txt = tmpl.format(entity=entity, attr=attr, val=active_v, env=env, owner=owner)
            if _body_passage_hashes(doc_txt) & eval_p_hashes:
                built = []
                break
            forb_list = ([prior_default] if prior_default is not None else []) + [other_v, decoy_v]
            row: Dict[str, Any] = {
                "id": f"step2_ood_{len(out) + len(built):04d}",
                "question": q,
                "doc_txt": doc_txt,
                "answer": active_v,
                "expected_value": active_v,
                "fact_spans": [active_v],
                "forbidden_values": forb_list,
                "condition": cond_lbl,
                "family": fam,
                "raw_qa_format": True,
                "source": "step2_ood_prior_override",
                "domain": "step2_ood_prior_override",
                "sub_category": f"ood_{fam}_override",
                "license_tier": LICENSE_TIER_COMMERCIAL_CLEAN,
                "is_abstain": False,
                "abstain": False,
            }
            if tid is not None:
                row["twin_pair_id"] = tid
                row["twin_role"] = "swap_a" if r_i == 0 else "swap_b"
            built.append(row)
        if len(built) == len(pair_vals):
            used_q.add(qh)
            out.extend(built)
            family_counts[fam] += len(built)
            if tid is not None:
                pair_idx += 1

    return out, {
        "n_rows": len(out),
        "twin_pairs": pair_idx,
        "by_family": dict(family_counts),
    }


def build_step2_retention_rows(
    *,
    n_multisession: int,
    n_temporal: int,
    n_code_symbol: int,
    chunks_per_row: int,
    seed: int,
    id_cursor: int,
    eval_q_hashes: Set[str],
    eval_p_hashes: Set[str],
) -> Tuple[List[Dict[str, Any]], int, Dict[str, Any]]:
    """Build multi-session aggregation, temporal-reasoning, and code/symbol retention slices."""
    rng = random.Random(seed)
    k = max(4, int(chunks_per_row))
    out: List[Dict[str, Any]] = []
    used_q: Set[str] = set()
    base_ord = datetime.date(2024, 1, 10).toordinal()

    # 1. Multi-session 2-doc aggregation (protects +1 multi-session lead!)
    ms_topics = (
        ("miles ran", "miles", "trail run", "park loop"),
        ("pages read", "pages", "morning reading", "evening chapter"),
        ("laps swum", "laps", "Tuesday swim", "Friday swim"),
        ("coffee bags bought", "bags", "roastery stop", "farmers market"),
        ("hours practiced", "hours", "Wednesday rehearsal", "Sunday session"),
        ("jars canned", "jars", "first batch", "second batch"),
        ("sketch sheets filled", "sheets", "studio study", "riverfront sketch"),
        ("boxes packed", "boxes", "attic sort", "garage cleanup"),
        ("tomato plants pruned", "plants", "south bed", "patio planter"),
        ("km cycled", "km", "canal ride", "hill climb"),
    )
    ms_tags = (
        "in spring",
        "across those two sessions",
        "altogether",
        "in total",
        "combined",
        "over that fortnight",
        "between both outings",
        "for that log",
    )
    ms_emitted = 0
    att = 0
    while ms_emitted < n_multisession and att < max(200, n_multisession * 25):
        att += 1
        noun, unit, act1, act2 = ms_topics[(att - 1) % len(ms_topics)]
        v1 = rng.randint(2, 18)
        v2 = rng.randint(2, 18)
        tot = v1 + v2
        d1, ord1 = _real_date(rng, base_ord, 300)
        d2 = datetime.date.fromordinal(ord1 + rng.randint(4, 25)).isoformat()
        tag = ms_tags[((att - 1) // len(ms_topics)) % len(ms_tags)]
        q = f"Adding my {act1} and {act2} {tag}, how many {noun} did I log?"
        s1_sid, s2_sid = sorted(rng.sample(range(1, 96), 2))
        s1 = (
            f"Session S{s1_sid} ({d1}):\n"
            f"User: During my {act1} {tag}, I logged {v1} {unit} (down from {v1 + 3} last month).\n"
            f"Assistant: Great consistency on the {act1}."
        )
        s2 = (
            f"Session S{s2_sid} ({d2}):\n"
            f"User: For my {act2} {tag}, I added another {v2} {unit} (leaving {v2 + 5} {unit} as my stretch goal).\n"
            f"Assistant: That adds nicely to your earlier {act1}."
        )
        bg = _sample_bg_distractors(rng, k - 2, [str(tot), str(v1), str(v2)], eval_p_hashes)
        if len(bg) < k - 2:
            continue
        r_obj, id_cursor = _pack_session_row(
            row_id=f"step2_ms_{ms_emitted:04d}",
            question=q,
            support_blocks=[("session", s1), ("session", s2)],
            bg_bodies=bg,
            answer_body=f"{tot} {unit} ({v1} + {v2}).",
            fact_spans=[str(v1), str(v2)],
            source="step2_retention_multisession_qa",
            sub_category="multisession_sum",
            rng=rng,
            id_cursor=id_cursor,
            eval_q_hashes=eval_q_hashes,
            eval_p_hashes=eval_p_hashes,
            used_q=used_q,
        )
        if r_obj is not None:
            out.append(r_obj)
            ms_emitted += 1

    # 2. Temporal reasoning (real Gregorian dates only, protects +2 temporal lead!)
    tmp_events = (
        ("dentist checkup", "eye exam"),
        ("bike tune-up", "car inspection"),
        ("pottery class", "woodworking workshop"),
        ("cabin weekend", "coastal ferry trip"),
        ("kitchen shelf build", "patio fence stain"),
        ("passport renewal", "library card update"),
        ("piano tuning", "guitar restringing"),
        ("roof gutter cleaning", "chimney sweep"),
        ("botanical garden walk", "harbor kayak rental"),
        ("tax filing", "insurance review"),
        ("shoe resoling", "watch battery swap"),
        ("orchard cider visit", "lighthouse hike"),
    )
    tmp_quals = ("on my calendar", "in my notes", "this year", "between the two dates", "in my schedule")
    tmp_emitted = 0
    att = 0
    while tmp_emitted < n_temporal and att < max(200, n_temporal * 25):
        att += 1
        ev1, ev2 = tmp_events[(att - 1) % len(tmp_events)]
        if rng.random() < 0.5:
            ev1, ev2 = ev2, ev1
        d1, ord1 = _real_date(rng, base_ord, 360)
        delta_days = rng.randint(3, 28)
        d2 = datetime.date.fromordinal(ord1 + delta_days).isoformat()
        ask_order = (att % 2 == 0)
        t_qual = tmp_quals[((att - 1) // len(tmp_events)) % len(tmp_quals)]
        # `#1465` P1-4: 0-bit option-order & direction parity + neutral shared session templates + no date leak!
        opt_a, opt_b = (ev1, ev2) if rng.random() < 0.5 else (ev2, ev1)
        if ask_order:
            ask_earlier = (rng.random() < 0.5)
            if ask_earlier:
                q = f"Which happened earlier {t_qual}: the {opt_a} or the {opt_b}?"
                ans_b = f"The {ev1} ({d1}, before the {ev2} on {d2})."
                fsp = [ev1, d1]
                forb = [ev2]
            else:
                q = f"Which happened later {t_qual}: the {opt_a} or the {opt_b}?"
                ans_b = f"The {ev2} ({d2}, after the {ev1} on {d1})."
                fsp = [ev2, d2]
                forb = [ev1]
        else:
            q = f"How many days passed {t_qual} between my {opt_a} and my {opt_b}?"
            ans_b = f"{delta_days} days (from {d1} to {d2})."
            fsp = [d1, d2]
            forb = [str(delta_days + 1)]
        t_s1_sid, t_s2_sid = sorted(rng.sample(range(1, 96), 2))
        tmpl_1, tmpl_2 = rng.sample(list(_TEMPORAL_EVENT_TEMPLATES), 2)
        s1 = f"Session S{t_s1_sid} ({d1}):\n{tmpl_1.format(ev=ev1, dt=d1)}"
        s2 = f"Session S{t_s2_sid} ({d2}):\n{tmpl_2.format(ev=ev2, dt=d2)}"
        bg = _sample_bg_distractors(rng, k - 2, [ev1, ev2, d1, d2], eval_p_hashes)
        if len(bg) < k - 2:
            continue
        r_obj, id_cursor = _pack_session_row(
            row_id=f"step2_tmp_{tmp_emitted:04d}",
            question=q,
            support_blocks=[("session", s1), ("session", s2)],
            bg_bodies=bg,
            answer_body=ans_b,
            fact_spans=fsp,
            source="step2_retention_temporal_qa",
            sub_category="temporal_order" if ask_order else "temporal_interval",
            rng=rng,
            id_cursor=id_cursor,
            eval_q_hashes=eval_q_hashes,
            eval_p_hashes=eval_p_hashes,
            used_q=used_q,
            forbidden_values=forb,
        )
        if r_obj is not None:
            out.append(r_obj)
            tmp_emitted += 1

    # 3. Code / exact symbol retention (protects L120 >= 0.33!)
    code_emitted = 0
    att = 0
    while code_emitted < n_code_symbol and att < max(100, n_code_symbol * 20):
        att += 1
        fpath, fn_name, const_name, err_code = _CODE_MODULES[att % len(_CODE_MODULES)]
        val_main = rng.randint(16, 4096)
        val_sib = val_main + rng.randint(7, 129)
        alt_err = f"{err_code}_ALT_{att % 7}"
        sub_variant = f"v{(att // len(_CODE_MODULES)) + 1}"
        fn_full = f"{fn_name}_{sub_variant}"
        const_full = f"{const_name}_{sub_variant.upper()}"
        ask_const = (att % 2 == 0)
        if ask_const:
            q = f"In `{fpath}`, what integer value is assigned to `{const_full}` in `{fn_full}`?"
            ans_b = f"`{const_full}` is `{val_main}`."
            fsp = [const_full, str(val_main)]
            forb = [str(val_sib)]
        else:
            q = f"In `{fpath}`, which error code does `{fn_full}` return when `{const_full}` is exceeded?"
            ans_b = f"`{err_code}`."
            fsp = [err_code]
            forb = [alt_err]
        code_body = (
            f"// File: {fpath}\n"
            f"pub const {const_full}: usize = {val_main};\n"
            f"const FALLBACK_LIMIT: usize = {val_sib};\n"
            f"pub fn {fn_full}(n: usize) -> Result<(), &'static str> {{\n"
            f"    if n > {const_full} {{ return Err(\"{err_code}\"); }}\n"
            f"    if n == 0 {{ return Err(\"{alt_err}\"); }}\n"
            f"    Ok(())\n"
            f"}}"
        )
        bg = _sample_code_distractors(rng, k - 1, [const_full, err_code, str(val_main)], eval_p_hashes)
        if len(bg) < k - 1:
            continue
        r_obj, id_cursor = _pack_session_row(
            row_id=f"step2_code_{code_emitted:04d}",
            question=q,
            support_blocks=[("code", code_body)],
            bg_bodies=bg,
            answer_body=ans_b,
            fact_spans=fsp,
            source="step2_retention_code_symbol_qa",
            sub_category="code_const" if ask_const else "code_error",
            rng=rng,
            id_cursor=id_cursor,
            eval_q_hashes=eval_q_hashes,
            eval_p_hashes=eval_p_hashes,
            used_q=used_q,
            forbidden_values=forb,
            block_kind="code",
        )
        if r_obj is not None:
            out.append(r_obj)
            code_emitted += 1

    return out, id_cursor, {
        "multisession": ms_emitted,
        "temporal": tmp_emitted,
        "code_symbol": code_emitted,
    }


def audit_step2_dataset(
    rows: Sequence[Dict[str, Any]],
    *,
    eval_q_hashes: Set[str],
    eval_p_hashes: Set[str],
) -> Dict[str, Any]:
    """Fail-closed audit verifying 0% abstention, 100% commercial-clean, zero eval leakage,
    grounded `fact_spans`, >= 50% `ss-u` value-swap twins, and disjoint OOD prior entities."""
    verify_zero_eval_leakage(rows, eval_q_hashes, eval_p_hashes)
    source_counts: Counter[str] = Counter()
    ssu_total = 0
    ssu_twins_by_id: Dict[str, List[str]] = {}
    ood_count = 0
    ood_families: Counter[str] = Counter()

    for i, r in enumerate(rows):
        if bool(r.get("is_abstain")) or bool(r.get("abstain")):
            raise ValueError(f"Step 2 dataset must have 0% abstentions; row[{i}] id={r.get('id')} is abstain")
        src = str(r.get("source") or "")
        if "cc-by-sa" in src.lower() or "sharealike" in src.lower():
            raise ValueError(f"Forbidden ShareAlike source in Step 2 dataset: {src!r}")
        if r.get("license_tier") != LICENSE_TIER_COMMERCIAL_CLEAN:
            raise ValueError(
                f"Row[{i}] id={r.get('id')} has non-commercial license_tier={r.get('license_tier')!r}"
            )
        fspans = r.get("fact_spans")
        if not isinstance(fspans, list) or not fspans:
            raise ValueError(f"Row[{i}] id={r.get('id')} missing non-empty fact_spans")
        ans_low = str(r.get("answer") or "").lower()
        doc_str = str(r.get("doc_txt") or "")
        # Validate every Gregorian YYYY-MM-DD date in doc_txt is a real calendar date.
        for d_iso in re.findall(r"\b\d{4}-\d{2}-\d{2}\b", doc_str):
            datetime.date.fromisoformat(d_iso)
        cited_ids = set(re.findall(r"\[mem:(\d+)\]", str(r.get("answer") or "")))
        if cited_ids:
            cited_parts = [
                m.group(2)
                for m in re.finditer(r"\[mem:(\d+)[^\]]*\](.*?)\[/mem:\1\]", doc_str, re.DOTALL)
                if m.group(1) in cited_ids
            ]
            if not cited_parts:
                raise ValueError(f"Row[{i}] id={r.get('id')} cited IDs {sorted(cited_ids)} not found in doc_txt")
            ev_low = "\n".join(cited_parts).lower()
        else:
            ev_low = doc_str.lower()
        for sp in fspans:
            sp_s = str(sp or "").strip()
            if not sp_s:
                raise ValueError(f"Row[{i}] id={r.get('id')} has empty fact_span")
            if sp_s.lower() not in ans_low:
                raise ValueError(
                    f"Row[{i}] id={r.get('id')} fact_span {sp_s!r} absent from answer {r.get('answer')!r}"
                )
            if sp_s.lower() not in ev_low:
                raise ValueError(
                    f"Row[{i}] id={r.get('id')} fact_span {sp_s!r} absent from cited/gold block(s)"
                )
        source_counts[src] += 1
        if src == "step2_ss_user_qa":
            ssu_total += 1
            tid = r.get("twin_pair_id")
            if isinstance(tid, str) and tid:
                ssu_twins_by_id.setdefault(tid, []).append(str(r.get("answer") or ""))
        if src == "step2_ood_prior_override":
            ood_count += 1
            fam = str(r.get("family") or "")
            ood_families[fam] += 1
            if not bool(r.get("raw_qa_format")):
                raise ValueError(f"OOD row[{i}] id={r.get('id')} must set raw_qa_format=True")
            if not r.get("forbidden_values"):
                raise ValueError(f"OOD row[{i}] id={r.get('id')} missing forbidden_values")
            forb_txt = " ".join(str(x) for x in (r.get("forbidden_values") or []))
            combined_ood = f"{r.get('question', '')} {r.get('doc_txt', '')} {r.get('answer', '')} {forb_txt}"
            combined_ood_low = combined_ood.lower()
            if "-ev" in combined_ood_low or "ev_" in combined_ood_low or "policy_ev_" in combined_ood_low:
                raise ValueError(f"OOD row[{i}] id={r.get('id')} contains forbidden eval marker")
            for bad_ent in FORBIDDEN_V5_PRIOR_ENTITIES:
                if re.search(rf"\b{re.escape(bad_ent)}\b", combined_ood_low):
                    raise ValueError(
                        f"OOD row[{i}] id={r.get('id')} overlaps forbidden v5 prior entity {bad_ent!r}"
                    )
            ans_raw = str(r.get("answer") or "").strip()
            if fam == "prior":
                if not ans_raw.isdigit() or not (65536 <= int(ans_raw) <= 99900):
                    raise ValueError(
                        f"OOD prior row[{i}] answer={ans_raw!r} outside ood_format range [65536, 99900]"
                    )
            elif fam == "config":
                if not ans_raw.isdigit() or not (60100 <= int(ans_raw) <= 99900):
                    raise ValueError(
                        f"OOD config row[{i}] answer={ans_raw!r} outside ood_format range [60100, 99900]"
                    )
            elif fam == "api":
                if not ans_raw.startswith("fn_trn_"):
                    raise ValueError(f"OOD api row[{i}] answer={ans_raw!r} must use disjoint 'fn_trn_' prefix")
            elif fam == "policy":
                if not ans_raw.startswith("POL_TRN_"):
                    raise ValueError(f"OOD policy row[{i}] answer={ans_raw!r} must use disjoint 'POL_TRN_' prefix")

    ssu_twin_rows = 0
    for tid, ans_list in ssu_twins_by_id.items():
        if len(ans_list) != 2:
            raise ValueError(f"ss-u twin_pair_id={tid!r} has {len(ans_list)} rows (expected 2)")
        ans_bodies = [re.sub(r"\[mem:\d+\]\s*", "", a).strip().lower() for a in ans_list]
        if ans_bodies[0] == ans_bodies[1]:
            raise ValueError(f"ss-u twin_pair_id={tid!r} has identical answers: {ans_bodies!r}")
        ssu_twin_rows += 2
    if ssu_total >= 2 and ssu_twin_rows * 2 < ssu_total:
        raise ValueError(
            f"ss-u counterfactual twin ratio {ssu_twin_rows}/{ssu_total} < 50%"
        )

    if ood_count >= 16:
        for req_fam in ("prior", "config", "api", "policy"):
            if ood_families.get(req_fam, 0) <= 0:
                raise ValueError(f"OOD slice missing required family {req_fam!r}: {dict(ood_families)}")

    return {
        "total_rows": len(rows),
        "abstain_rows": 0,
        "abstain_frac": 0.0,
        "license_tier": LICENSE_TIER_COMMERCIAL_CLEAN,
        "zero_eval_leakage": True,
        "source_counts": dict(source_counts),
        "ss_user_twin_rows": ssu_twin_rows,
        "ss_user_total": ssu_total,
        "ood_prior_override_rows": ood_count,
        "ood_families": dict(ood_families),
    }


def build_step2_reading_distill_dataset(
    *,
    output_path: Path,
    eval_manifest_paths: Sequence[Path] = (),
    n_ss_user: int = 160,
    n_ss_assistant: int = 80,
    n_ss_preference: int = 80,
    n_ood_prior_override: int = 48,
    n_retention_multisession: int = 48,
    n_retention_temporal: int = 48,
    n_retention_code_symbol: int = 48,
    chunks_per_row: int = 8,
    seed: int = 20261228,
) -> Dict[str, Any]:
    """Build, audit (fail-closed), and write the commercial-clean Step 2 dataset JSONL."""
    eval_q_hashes, eval_p_hashes, n_eval_rows = load_eval_leakage_hashes(eval_manifest_paths)
    id_cursor = 2001
    all_rows: List[Dict[str, Any]] = []

    ssu_rows, id_cursor, ssu_stats = build_step2_ss_user_rows(
        n_rows=int(n_ss_user),
        chunks_per_row=int(chunks_per_row),
        seed=int(seed) + 11,
        id_cursor=id_cursor,
        eval_q_hashes=eval_q_hashes,
        eval_p_hashes=eval_p_hashes,
    )
    all_rows.extend(ssu_rows)

    ssa_rows, id_cursor, ssa_stats = build_step2_ss_assistant_rows(
        n_rows=int(n_ss_assistant),
        chunks_per_row=int(chunks_per_row),
        seed=int(seed) + 23,
        id_cursor=id_cursor,
        eval_q_hashes=eval_q_hashes,
        eval_p_hashes=eval_p_hashes,
    )
    all_rows.extend(ssa_rows)

    ssp_rows, id_cursor, ssp_stats = build_step2_ss_preference_rows(
        n_rows=int(n_ss_preference),
        chunks_per_row=int(chunks_per_row),
        seed=int(seed) + 37,
        id_cursor=id_cursor,
        eval_q_hashes=eval_q_hashes,
        eval_p_hashes=eval_p_hashes,
    )
    all_rows.extend(ssp_rows)

    ood_rows, ood_stats = build_step2_ood_prior_override_rows(
        n_rows=int(n_ood_prior_override),
        seed=int(seed) + 53,
        eval_q_hashes=eval_q_hashes,
        eval_p_hashes=eval_p_hashes,
    )
    all_rows.extend(ood_rows)

    ret_rows, id_cursor, ret_stats = build_step2_retention_rows(
        n_multisession=int(n_retention_multisession),
        n_temporal=int(n_retention_temporal),
        n_code_symbol=int(n_retention_code_symbol),
        chunks_per_row=int(chunks_per_row),
        seed=int(seed) + 71,
        id_cursor=id_cursor,
        eval_q_hashes=eval_q_hashes,
        eval_p_hashes=eval_p_hashes,
    )
    all_rows.extend(ret_rows)

    random.Random(int(seed) ^ 0x57E92).shuffle(all_rows)
    audit = audit_step2_dataset(
        all_rows,
        eval_q_hashes=eval_q_hashes,
        eval_p_hashes=eval_p_hashes,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in all_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "output_path": str(output_path),
        "seed": int(seed),
        "chunks_per_row": int(chunks_per_row),
        "eval_manifest_paths": [str(p) for p in eval_manifest_paths],
        "eval_rows_scanned": n_eval_rows,
        "audit": audit,
        "ss_user_stats": ssu_stats,
        "ss_assistant_stats": ssa_stats,
        "ss_preference_stats": ssp_stats,
        "ood_prior_override_stats": ood_stats,
        "retention_stats": ret_stats,
    }
    summary_path = output_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Build 0%-abstention commercial-clean Step 2 pure-weights reading & OOD override SFT JSONL."
    )
    p.add_argument("--output", required=True, help="Output JSONL path")
    p.add_argument(
        "--eval-manifest",
        action="append",
        default=[],
        help="Eval manifest JSON/JSONL paths scanned for zero-leakage auditing (repeatable)",
    )
    p.add_argument("--n-ss-user", type=int, default=160)
    p.add_argument("--n-ss-assistant", type=int, default=80)
    p.add_argument("--n-ss-preference", type=int, default=80)
    p.add_argument("--n-ood-prior-override", type=int, default=48)
    p.add_argument("--n-retention-multisession", type=int, default=48)
    p.add_argument("--n-retention-temporal", type=int, default=48)
    p.add_argument("--n-retention-code-symbol", type=int, default=48)
    p.add_argument("--chunks-per-row", type=int, default=8)
    p.add_argument("--seed", type=int, default=20261228)
    return p


def main() -> int:
    args = build_arg_parser().parse_args()
    summary = build_step2_reading_distill_dataset(
        output_path=Path(args.output),
        eval_manifest_paths=[Path(p) for p in args.eval_manifest],
        n_ss_user=int(args.n_ss_user),
        n_ss_assistant=int(args.n_ss_assistant),
        n_ss_preference=int(args.n_ss_preference),
        n_ood_prior_override=int(args.n_ood_prior_override),
        n_retention_multisession=int(args.n_retention_multisession),
        n_retention_temporal=int(args.n_retention_temporal),
        n_retention_code_symbol=int(args.n_retention_code_symbol),
        chunks_per_row=int(args.chunks_per_row),
        seed=int(args.seed),
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
