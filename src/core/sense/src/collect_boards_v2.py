"""P1: Collect 5,000 open-licensed, routed .kicad_pcb boards + co-located .kicad_sch.

Features:
- Reuses all 450 v1 boards from data/manifest.json and backfills co-located .kicad_sch
- Locks v1_test_68 (68 boards / 47 repos) and LukeVassallo/RL_PCB (9 boards) + their
  SHA-256 and structural netlist fingerprints so ZERO leakage can ever enter v2_train/v2_val
- Adaptive Domain/Org x Date-Slice x Star-Window GitHub Repo Search (breaks 1,000-result cap)
- Thread-safe GitHub rate-limit handling (sleeps until X-RateLimit-Reset + 2s, never drops scale)
- Strict license allowlist, anti-keyboard/LED/breakout guard, zero 3D/media bloat
- Frequent checkpoints (every 50 boards) to data/manifest_v2.json + status_v2.json
- Union-find grouped splits by (repo, struct_fingerprint) ensuring v2_test is strict superset
  of v1_test_68
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import posixpath
import random
import re
import subprocess
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import quote

import requests
from requests.adapters import HTTPAdapter

from .kicad_parser_v2 import parse_kicad_pcb_text_v2, parse_kicad_pcb_v2
from .kicad_sch_parser import (
    find_referenced_sheetfiles,
    match_schematic_to_board,
    parse_kicad_sch_tree,
)
from .schema_v2 import compute_structural_fingerprint
from .status_v2 import update_status_v2

LAB_ROOT = Path(__file__).resolve().parent.parent

ALLOWED_SPDX_V2: Set[str] = {
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "CERN-OHL-1.2",
    "CERN-OHL-P-2.0",
    "CERN-OHL-S-2.0",
    "CERN-OHL-W-2.0",
    "CC-BY-4.0",
    "CC-BY-3.0",
    "CC-BY-SA-4.0",
    "CC-BY-SA-3.0",
    "ISC",
    "TAPR-OHL-1.0",
    "Unlicense",
    "CC0-1.0",
}

BAD_PATH_PARTS = (
    "/backup/", "/backups/", "/old/", "/archive/", "/deprecated/",
    "/template/", "/templates/", "/panel/", "/panelized/", "/jlcpcb_panel",
    "kicad_pcb-bak", "_autosave", "-bak", "-backups/",
)

FORBIDDEN_REPO_RE = re.compile(
    r"(?:^|[\s_\-/])(keyboard|keycap|macropad|numpad|splitkb|ergogen|zmk|qmk|"
    r"corne|lily58|sofle|ferris|dactyl|keymatrix|led[\-_]?matrix|kicad[\-_]?lib|"
    r"footprints|3dmodels|symbols)(?:$|[\s_\-/])",
    re.IGNORECASE,
)

# Open-hardware organizations (V2_SPEC.md)
# Format: (domain_tag, query_string)
OPEN_HW_ORGS: List[Tuple[str, str]] = [
    ("analog_adc", "org:greatscottgadgets"),
    ("mcu_xtal", "org:OLIMEX"),
    ("audio_codec", "org:wntrblm"),
    ("mcu_xtal", "org:mnt"),
    ("usb_esd", "org:glasgowembedded"),
    ("rf_sdr", "org:open-sdr"),
    ("robotics_fc", "org:betaflight kicad"),
    ("robotics_fc", "org:px4 kicad"),
    ("audio_codec", "org:moddevices"),
    ("audio_codec", "org:bela kicad"),
    ("audio_codec", "org:electrosmith"),
    ("dcdc_power", "org:pololu kicad"),
    ("mcu_xtal", "org:pimoroni kicad"),
    ("mcu_xtal", "org:UnexpectedMaker"),
    ("sensor_imu", "org:soldered kicad"),
    ("mcu_xtal", "org:1bitsquared"),
    ("robotics_fc", "org:bitcraze kicad"),
    ("mcu_xtal", "org:machdyne"),
    ("mcu_xtal", "org:arturo182"),
    ("analog_adc", "org:alpenglow"),
    ("sensor_imu", "org:sparkfun kicad"),
    ("sensor_imu", "org:adafruit kicad"),
    ("sensor_imu", "org:seeed-studio kicad"),
    ("mcu_xtal", "org:SolderedElectronics kicad"),
    ("rf_sdr", "org:meshtastic kicad"),
    ("mcu_xtal", "org:boldport"),
    ("mcu_xtal", "org:espressif kicad"),
    ("mcu_xtal", "org:raspberrypi kicad"),
]

# Targeted hardware domain queries
DOMAIN_QUERIES: List[Tuple[str, str]] = [
    ("audio_codec", "kicad audio"),
    ("audio_codec", "kicad dac"),
    ("audio_codec", "kicad codec"),
    ("audio_codec", "kicad synth"),
    ("audio_codec", "kicad amplifier"),
    ("audio_codec", "kicad eurorack"),
    ("mcu_xtal", "kicad stm32"),
    ("mcu_xtal", "kicad rp2040"),
    ("mcu_xtal", "kicad esp32"),
    ("mcu_xtal", "kicad nrf52"),
    ("mcu_xtal", "kicad fpga"),
    ("mcu_xtal", "kicad samd"),
    ("mcu_xtal", "kicad cm4"),
    ("dcdc_power", "kicad buck"),
    ("dcdc_power", "kicad boost"),
    ("dcdc_power", "kicad bms"),
    ("dcdc_power", "kicad pmic"),
    ("dcdc_power", "kicad motor"),
    ("dcdc_power", "kicad esc"),
    ("dcdc_power", "kicad power supply"),
    ("dcdc_power", "kicad charger"),
    ("usb_esd", "kicad usb-c"),
    ("usb_esd", "kicad usb"),
    ("usb_esd", "kicad ethernet"),
    ("usb_esd", "kicad can"),
    ("usb_esd", "kicad rs485"),
    ("rf_sdr", "kicad lora"),
    ("rf_sdr", "kicad sdr"),
    ("rf_sdr", "kicad gnss"),
    ("rf_sdr", "kicad rf"),
    ("rf_sdr", "kicad ble"),
    ("analog_adc", "kicad adc"),
    ("analog_adc", "kicad opamp"),
    ("analog_adc", "kicad instrumentation"),
    ("analog_adc", "kicad daq"),
    ("sensor_imu", "kicad sensor"),
    ("sensor_imu", "kicad imu"),
    ("robotics_fc", "kicad drone"),
    ("robotics_fc", "kicad flight controller"),
    ("robotics_fc", "kicad robotics"),
]

BROAD_QUERIES: List[Tuple[str, str]] = [
    ("general_kicad", "kicad"),
    ("general_kicad", "kicad_pcb"),
    ("general_kicad", "topic:kicad-pcb"),
    ("general_kicad", "topic:kicad"),
    ("open_hw", "topic:open-hardware kicad"),
    ("general_kicad", "kicad pcb"),
]

CODE_SIZE_BUCKETS: List[Tuple[int, int]] = [
    (12_000, 22_000),
    (22_000, 35_000),
    (35_000, 50_000),
    (50_000, 70_000),
    (70_000, 95_000),
    (95_000, 130_000),
    (130_000, 180_000),
    (180_000, 250_000),
    (250_000, 360_000),
    (360_000, 520_000),
    (520_000, 800_000),
    (800_000, 1_400_000),
    (1_400_000, 3_000_000),
]

STAR_WINDOWS: List[str] = [
    "stars:>=20",
    "stars:5..19",
    "stars:1..4",
]


def get_gh_token() -> str:
    tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if tok:
        return tok.strip()
    out = subprocess.check_output(["gh", "auth", "token"], text=True).strip()
    if not out:
        raise RuntimeError("Could not obtain GitHub token from `gh auth token`.")
    return out


def make_session(token: Optional[str] = None, pool_size: int = 32) -> requests.Session:
    s = requests.Session()
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    hdrs = {"User-Agent": "pcb-gnn-lab-v2-collector/1.0"}
    if token:
        hdrs.update(
            {
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            }
        )
    s.headers.update(hdrs)
    return s


def infer_license_from_text_v2(text: str) -> Optional[str]:
    head = text[:5000].lower()
    if "noncommercial" in head or "non-commercial" in head or "cc-by-nc" in head or "no derivatives" in head or "cc-by-nd" in head:
        return None
    if "gnu general public license" in head or "gnu lesser general public" in head or "gnu affero" in head:
        return None
    if "cern open hardware licence" in head or "cern open hardware license" in head or "cern-ohl" in head:
        if "strongly reciprocal" in head or "cern-ohl-s" in head:
            return "CERN-OHL-S-2.0"
        if "weakly reciprocal" in head or "cern-ohl-w" in head:
            return "CERN-OHL-W-2.0"
        if "permissive" in head or "cern-ohl-p" in head:
            return "CERN-OHL-P-2.0"
        return "CERN-OHL-1.2"
    if "tapr open hardware license" in head:
        return "TAPR-OHL-1.0"
    if "creative commons attribution-sharealike" in head or "cc-by-sa" in head or "cc by-sa" in head:
        return "CC-BY-SA-3.0" if "3.0" in head else "CC-BY-SA-4.0"
    if "creative commons attribution" in head or "cc-by-4" in head or "cc by 4" in head or "cc-by-3" in head:
        return "CC-BY-3.0" if "3.0" in head else "CC-BY-4.0"
    if "cc0 1.0" in head or "creative commons zero" in head:
        return "CC0-1.0"
    if "the unlicense" in head or "into the public domain" in head:
        return "Unlicense"
    if "isc license" in head or "permission to use, copy, modify, and/or distribute" in head:
        return "ISC"
    if "mit license" in head or "permission is hereby granted, free of charge" in head:
        return "MIT"
    if "apache license" in head and "version 2.0" in head:
        return "Apache-2.0"
    if "redistribution and use in source and binary forms" in head and "neither the name" in head:
        return "BSD-3-Clause"
    if "redistribution and use in source and binary forms" in head:
        return "BSD-2-Clause"
    return None


class RateLimitedClient:
    """Thread-safe GitHub REST client that respects X-RateLimit-Reset + 2s cleanly."""

    def __init__(self, api_session: requests.Session, raw_session: requests.Session) -> None:
        self.api = api_session
        self.raw = raw_session
        self._lock = threading.Lock()
        self._cooldown_until: Dict[str, float] = {"core": 0.0, "search": 0.0, "code_search": 0.0, "graphql": 0.0}
        self._last_ts: Dict[str, float] = {"search": 0.0, "code_search": 0.0}

    def _wait_if_cooled(self, bucket: str) -> None:
        while True:
            with self._lock:
                until = self._cooldown_until.get(bucket, 0.0)
                now = time.time()
                extra = 0.0
                if bucket == "search":
                    since = now - self._last_ts["search"]
                    if since < 2.15:
                        extra = 2.15 - since
                elif bucket == "code_search":
                    since = now - self._last_ts["code_search"]
                    if since < 6.25:
                        extra = 6.25 - since
                wait_for = max(until - now, extra)
                if wait_for <= 0:
                    if bucket in self._last_ts:
                        self._last_ts[bucket] = time.time()
                    return
            if wait_for > 15.0:
                print(
                    f"[rate-limit] Bucket '{bucket}' sleeping {wait_for:.1f}s until reset...",
                    flush=True,
                )
            time.sleep(min(wait_for, 30.0))

    def api_get(
        self,
        url: str,
        params: Optional[Dict[str, Any]] = None,
        bucket: str = "core",
        max_attempts: int = 5,
    ) -> Optional[Any]:
        for attempt in range(max_attempts):
            self._wait_if_cooled(bucket)
            try:
                resp = self.api.get(url, params=params, timeout=20)
                rem = resp.headers.get("X-RateLimit-Remaining")
                reset = resp.headers.get("X-RateLimit-Reset")
                if rem is not None and reset is not None:
                    try:
                        rem_i = int(rem)
                        reset_i = int(reset)
                        if rem_i <= (1 if bucket == "search" else 4):
                            with self._lock:
                                target = float(reset_i + 2)
                                if target > self._cooldown_until[bucket]:
                                    self._cooldown_until[bucket] = target
                    except ValueError:
                        pass

                if resp.status_code == 200:
                    return resp.json()

                if resp.status_code in (403, 429):
                    retry_after = resp.headers.get("Retry-After")
                    if retry_after and retry_after.isdigit():
                        wait_s = int(retry_after) + 2
                    elif reset and reset.isdigit():
                        wait_s = max(5, int(reset) - int(time.time()) + 2)
                    else:
                        wait_s = 60 * (attempt + 1)
                    with self._lock:
                        self._cooldown_until[bucket] = max(
                            self._cooldown_until[bucket], time.time() + wait_s
                        )
                    print(
                        f"[rate-limit] HTTP {resp.status_code} on {bucket} ({url[:55]}), "
                        f"cooling down {wait_s}s...",
                        flush=True,
                    )
                    continue

                if resp.status_code in (404, 409, 422, 451):
                    return None
                time.sleep(2.0 * (attempt + 1))
            except requests.RequestException:
                time.sleep(2.0 * (attempt + 1))
        return None

    def raw_get_bytes(self, url: str, timeout: int = 20) -> Optional[bytes]:
        for attempt in range(2):
            try:
                resp = self.raw.get(url, timeout=timeout)
                if resp.status_code == 200:
                    return resp.content
                if resp.status_code in (404, 451):
                    return None
            except requests.RequestException:
                time.sleep(0.5 * (attempt + 1))
        return None

    def graphql_post(self, query: str) -> Optional[Dict[str, Any]]:
        for attempt in range(4):
            self._wait_if_cooled("graphql")
            try:
                resp = self.api.post(
                    "https://api.github.com/graphql",
                    json={"query": query},
                    timeout=25,
                )
                rem = resp.headers.get("X-RateLimit-Remaining")
                reset = resp.headers.get("X-RateLimit-Reset")
                if rem is not None and reset is not None:
                    try:
                        if int(rem) <= 10:
                            with self._lock:
                                self._cooldown_until["graphql"] = max(
                                    self._cooldown_until["graphql"], float(int(reset) + 2)
                                )
                    except ValueError:
                        pass
                if resp.status_code == 200:
                    return resp.json()
                if resp.status_code in (403, 429):
                    wait_s = max(5, int(reset) - int(time.time()) + 2) if (reset and reset.isdigit()) else 60
                    with self._lock:
                        self._cooldown_until["graphql"] = max(
                            self._cooldown_until["graphql"], time.time() + wait_s
                        )
                    continue
                time.sleep(2.0)
            except requests.RequestException:
                time.sleep(2.0)
        return None


def resolve_repos_graphql_batch(
    client: RateLimitedClient,
    repo_names: List[str],
    seen_repos: Dict[str, Dict[str, Any]],
    locked_repos: Set[str],
    batch_size: int = 40,
) -> int:
    """Resolve isFork, licenseInfo, defaultBranchRef, stargazerCount for 40 repos per 1 GraphQL point."""
    added = 0
    for i in range(0, len(repo_names), batch_size):
        chunk = [r for r in repo_names[i : i + batch_size] if "/" in r and r not in seen_repos and r.lower() not in locked_repos]
        if not chunk:
            continue
        parts = []
        alias_map: Dict[str, str] = {}
        for idx, fn in enumerate(chunk):
            owner, name = fn.split("/", 1)
            alias = f"r{idx}"
            alias_map[alias] = fn
            parts.append(
                f'{alias}: repository(owner: {json.dumps(owner)}, name: {json.dumps(name)}) '
                f'{{ nameWithOwner isFork stargazerCount description licenseInfo {{ spdxId }} defaultBranchRef {{ name }} }}'
            )
        q = "query { " + " ".join(parts) + " }"
        res = client.graphql_post(q)
        data = (res or {}).get("data") or {}
        for alias, fn in alias_map.items():
            robj = data.get(alias)
            if not robj or robj.get("isFork"):
                continue
            full_name = robj.get("nameWithOwner") or fn
            if full_name.lower() in locked_repos:
                continue
            lic_obj = robj.get("licenseInfo")
            spdx = lic_obj.get("spdxId") if isinstance(lic_obj, dict) else None
            # Require explicit allowed SPDX or NOASSERTION (for CERN-OHL/CC-BY LICENSE file check)
            if spdx not in ALLOWED_SPDX_V2 and spdx != "NOASSERTION":
                continue
            desc = robj.get("description") or ""
            if FORBIDDEN_REPO_RE.search(f"{full_name} {desc}"):
                continue
            dbr = robj.get("defaultBranchRef") or {}
            branch = dbr.get("name") or "main"
            if full_name not in seen_repos:
                seen_repos[full_name] = {
                    "full_name": full_name,
                    "default_branch": branch,
                    "stars": int(robj.get("stargazerCount") or 0),
                    "license": {"spdx_id": spdx} if spdx else None,
                    "description": desc[:180],
                    "domain_tags": ["code_search_pcb"],
                    "has_known_pcb": True,
                }
                added += 1
    return added


def search_code_pcb_bucket(
    client: RateLimitedClient,
    lo_bytes: int,
    hi_bytes: int,
    seen_repos: Dict[str, Dict[str, Any]],
    locked_repos: Set[str],
    max_pages: int = 5,
    keyword: str = "kicad_pcb",
    start_page: int = 1,
) -> int:
    """Discover guaranteed .kicad_pcb repos via GitHub Code Search + GraphQL metadata resolution."""
    q = f"{keyword} extension:kicad_pcb size:{lo_bytes}..{hi_bytes}"
    found_repos: List[str] = []
    seen_local: Set[str] = set()
    for page in range(start_page, start_page + max_pages):
        if page > 10:
            break
        data = client.api_get(
            "https://api.github.com/search/code",
            params={"q": q, "per_page": 100, "page": page},
            bucket="code_search",
        )
        if not data or not data.get("items"):
            break
        items = data["items"]
        for it in items:
            repo_obj = it.get("repository") or {}
            fn = repo_obj.get("full_name") or ""
            if fn and fn not in seen_local and fn not in seen_repos and fn.lower() not in locked_repos:
                if not FORBIDDEN_REPO_RE.search(fn):
                    seen_local.add(fn)
                    found_repos.append(fn)
        if len(items) < 100:
            break
    if not found_repos:
        return 0
    return resolve_repos_graphql_batch(client, found_repos, seen_repos, locked_repos)


def verify_repo_license_v2(client: RateLimitedClient, repo_obj: Dict[str, Any]) -> Optional[str]:
    spdx = (repo_obj.get("license") or {}).get("spdx_id")
    if spdx in ALLOWED_SPDX_V2:
        return spdx
    # Allow NOASSERTION (and None when discovered via known .kicad_pcb code search) ONLY if root LICENSE* verifies!
    if spdx not in ("NOASSERTION", None):
        return None
    if spdx is None and not repo_obj.get("has_known_pcb"):
        return None
    full_name = repo_obj["full_name"]
    branch = repo_obj.get("default_branch", "main")
    for fname in ("LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING"):
        url = f"https://raw.githubusercontent.com/{full_name}/{quote(branch)}/{fname}"
        raw = client.raw_get_bytes(url, timeout=8)
        if raw:
            inferred = infer_license_from_text_v2(raw.decode("utf-8", errors="replace"))
            if inferred in ALLOWED_SPDX_V2:
                return inferred
            return None
    return None


def _date_midpoint(d1: str, d2: str) -> Optional[str]:
    import datetime as dt

    a = dt.date.fromisoformat(d1)
    b = dt.date.fromisoformat(d2)
    if (b - a).days <= 2:
        return None
    mid = a + (b - a) // 2
    return mid.isoformat()


def search_query_adaptive(
    client: RateLimitedClient,
    domain_tag: str,
    base_q: str,
    date_start: str,
    date_end: str,
    seen_repos: Dict[str, Dict[str, Any]],
    locked_repos: Set[str],
    max_pages: int = 10,
) -> int:
    """Run GitHub repo search; auto-subdivide date window if total_count > 950."""
    q = f"{base_q} fork:false created:{date_start}..{date_end}"
    first = client.api_get(
        "https://api.github.com/search/repositories",
        params={"q": q, "sort": "stars", "order": "desc", "per_page": 100, "page": 1},
        bucket="search",
    )
    if not first:
        return 0

    tot = int(first.get("total_count", 0))
    if tot > 950:
        mid = _date_midpoint(date_start, date_end)
        if mid is not None:
            import datetime as dt

            next_day = (dt.date.fromisoformat(mid) + dt.timedelta(days=1)).isoformat()
            a = search_query_adaptive(
                client, domain_tag, base_q, date_start, mid, seen_repos, locked_repos, max_pages
            )
            b = search_query_adaptive(
                client, domain_tag, base_q, next_day, date_end, seen_repos, locked_repos, max_pages
            )
            return a + b

    added = 0

    def _consume(items: List[Dict[str, Any]]) -> None:
        nonlocal added
        for r in items:
            if r.get("fork"):
                continue
            fn = r.get("full_name", "")
            if not fn or fn.lower() in locked_repos:
                continue
            lic = (r.get("license") or {}).get("spdx_id")
            if lic not in ALLOWED_SPDX_V2 and lic != "NOASSERTION":
                continue
            desc = r.get("description") or ""
            if FORBIDDEN_REPO_RE.search(f"{fn} {desc}"):
                continue
            if int(r.get("size", 0)) < 5:
                continue
            if fn not in seen_repos:
                seen_repos[fn] = {
                    "full_name": fn,
                    "default_branch": r.get("default_branch", "main"),
                    "stars": int(r.get("stargazers_count", 0)),
                    "license": r.get("license"),
                    "description": desc[:180],
                    "domain_tags": [domain_tag],
                }
                added += 1
            elif domain_tag not in seen_repos[fn]["domain_tags"]:
                seen_repos[fn]["domain_tags"].append(domain_tag)

    items1 = first.get("items") or []
    _consume(items1)
    if len(items1) == 100 and tot > 100:
        n_pages = min(max_pages, math.ceil(min(tot, 1000) / 100.0))
        for page in range(2, n_pages + 1):
            data = client.api_get(
                "https://api.github.com/search/repositories",
                params={"q": q, "sort": "stars", "order": "desc", "per_page": 100, "page": page},
                bucket="search",
            )
            if not data or not data.get("items"):
                break
            _consume(data["items"])
            if len(data["items"]) < 100:
                break
    return added


def discover_pcb_and_sch_in_repo(
    client: RateLimitedClient,
    repo_info: Dict[str, Any],
    max_per_repo: int = 6,
) -> List[Dict[str, Any]]:
    spdx = verify_repo_license_v2(client, repo_info)
    if not spdx:
        return []
    full_name = repo_info["full_name"]
    branch = repo_info["default_branch"]
    tree = client.api_get(
        f"https://api.github.com/repos/{full_name}/git/trees/{quote(branch)}?recursive=1",
        bucket="core",
    )
    if not tree or not isinstance(tree.get("tree"), list):
        return []

    pcb_entries: List[Tuple[str, int]] = []
    sch_files_by_dir: Dict[str, Dict[str, int]] = defaultdict(dict)
    all_sch_sizes: Dict[str, int] = {}

    for entry in tree["tree"]:
        if entry.get("type") != "blob":
            continue
        path = entry.get("path", "")
        low = "/" + path.lower()
        size = int(entry.get("size", 0))
        if low.endswith(".kicad_pcb"):
            if any(bad in low for bad in BAD_PATH_PARTS):
                continue
            if 5_000 <= size <= 15_000_000:
                pcb_entries.append((path, size))
        elif low.endswith(".kicad_sch"):
            if any(bad in low for bad in BAD_PATH_PARTS):
                continue
            if 200 <= size <= 4_000_000:
                all_sch_sizes[path] = size
                pdir = posixpath.dirname(path)
                sch_files_by_dir[pdir][path] = size

    if not pcb_entries:
        return []

    # Score candidate PCBs: prefer ones with co-located .kicad_sch and clean mid-range sizes
    scored: List[Tuple[int, int, str, int, Optional[str]]] = []
    for path, size in pcb_entries:
        pdir = posixpath.dirname(path)
        stem = posixpath.splitext(posixpath.basename(path))[0]
        expected_sch = posixpath.join(pdir, f"{stem}.kicad_sch") if pdir else f"{stem}.kicad_sch"
        dir_schs = sch_files_by_dir.get(pdir, {})
        root_sch: Optional[str] = None
        if expected_sch in all_sch_sizes:
            root_sch = expected_sch
        elif dir_schs:
            # Pick largest .kicad_sch in same directory as fallback root
            root_sch = max(dir_schs.keys(), key=lambda p: dir_schs[p])

        has_sch_prio = 0 if root_sch else 1
        size_prio = 0 if 30_000 <= size <= 5_000_000 else 1
        scored.append((has_sch_prio, size_prio, path, size, root_sch))

    scored.sort(key=lambda x: (x[0], x[1], -x[3]))

    picked: List[Dict[str, Any]] = []
    seen_dirs: Set[str] = set()
    # First pass: diverse subdirectories
    for _, _, path, size, root_sch in scored:
        pdir = posixpath.dirname(path)
        if pdir in seen_dirs:
            continue
        seen_dirs.add(pdir)
        picked.append(
            {
                "repo": full_name,
                "branch": branch,
                "path": path,
                "size": size,
                "license_spdx": spdx,
                "stars": repo_info["stars"],
                "domain_tags": repo_info["domain_tags"],
                "description": repo_info["description"][:160],
                "root_sch_path": root_sch,
                "all_sch_sizes": all_sch_sizes,
            }
        )
        if len(picked) >= max_per_repo:
            break

    if len(picked) < max_per_repo:
        picked_paths = {p["path"] for p in picked}
        for _, _, path, size, root_sch in scored:
            if path in picked_paths:
                continue
            picked.append(
                {
                    "repo": full_name,
                    "branch": branch,
                    "path": path,
                    "size": size,
                    "license_spdx": spdx,
                    "stars": repo_info["stars"],
                    "domain_tags": repo_info["domain_tags"],
                    "description": repo_info["description"][:160],
                    "root_sch_path": root_sch,
                    "all_sch_sizes": all_sch_sizes,
                }
            )
            if len(picked) >= max_per_repo:
                break

    return picked


def _passes_anti_trash_filter(board) -> Tuple[bool, float]:
    active = [c for c in board.components if not c.dnp]
    if len(active) < 7:
        return False, 0.0

    ics = [c for c in active if c.category == "IC" and c.pin_count >= 4]
    passives = [
        c for c in active
        if c.category in ("R", "C", "L", "FB", "XTAL", "TVS")
    ]
    if len(ics) < 1 or len(passives) < 6:
        return False, 0.0
    if board.num_segments < 25 or board.routed_net_ratio < 0.70:
        return False, 0.0
    if board.board_w_mm < 5.0 or board.board_h_mm < 5.0:
        return False, 0.0

    # Anti-keyboard / anti-LED-matrix / anti-breakout guard
    trivial_cnt = 0
    keyswitch_cnt = 0
    addr_led_cnt = 0
    for c in active:
        comb = f"{c.ref} {c.value} {c.footprint}".lower()
        pref_alpha = re.match(r"^([A-Z_]+)", c.ref.upper())
        pfx = pref_alpha.group(1) if pref_alpha else ""
        is_keyswitch = any(k in comb for k in ("cherry", "kailh", "keyswitch", "mx_pcb", "choc")) or pfx in ("SW", "KEY", "MX", "CHOC")
        is_addr_led = any(k in comb for k in ("ws2812", "sk6812", "neopixel", "apa102"))
        if is_keyswitch:
            keyswitch_cnt += 1
        if is_addr_led:
            addr_led_cnt += 1
        if (
            c.category == "CONN"
            or pfx in ("SW", "KEY", "K", "MX", "CHOC", "TP", "MH", "FID", "H", "LED")
            or is_keyswitch
            or is_addr_led
            or (c.category == "OTHER" and any(k in comb for k in ("led", "switch", "button", "testpoint", "mounting")))
        ):
            trivial_cnt += 1

    if trivial_cnt / len(active) >= 0.70:
        return False, 0.0
    if keyswitch_cnt >= 16:
        return False, 0.0
    if addr_led_cnt >= 24 and len(ics) <= 2 and len(passives) < 20:
        return False, 0.0

    unique_xy = {(round(c.x, 1), round(c.y, 1)) for c in active}
    if len(unique_xy) < max(6, len(active) // 3):
        return False, 0.0

    ic_pts = [(ic.x, ic.y) for ic in ics]
    min_dists = sorted(min(math.hypot(p.x - ix, p.y - iy) for ix, iy in ic_pts) for p in passives[:80])
    med_dist = min_dists[len(min_dists) // 2]
    if not (0.15 <= med_dist <= 60.0):
        return False, 0.0
    return True, med_dist


def fetch_and_match_schematic(
    client: RateLimitedClient,
    repo: str,
    branch: str,
    pcb_rel_path: str,
    board,
    root_sch_override: Optional[str] = None,
    all_sch_sizes: Optional[Dict[str, int]] = None,
) -> Optional[Tuple[bool, float, str, Dict[str, bytes]]]:
    """Fetch root .kicad_sch + hierarchical Sheetfile children and validate >= 60% RefDes match."""
    if root_sch_override:
        root_rel = root_sch_override
    else:
        root_rel = re.sub(r"\.kicad_pcb$", ".kicad_sch", pcb_rel_path, flags=re.IGNORECASE)
        if root_rel == pcb_rel_path:
            return None

    fetched: Dict[str, bytes] = {}
    root_dir = posixpath.dirname(root_rel)

    def _download_sch(rel_repo_path: str) -> Optional[str]:
        norm = posixpath.normpath(rel_repo_path.replace("\\", "/"))
        if norm in fetched:
            return fetched[norm].decode("utf-8", errors="replace")
        if all_sch_sizes is not None and norm not in all_sch_sizes:
            return None
        url = f"https://raw.githubusercontent.com/{repo}/{quote(branch)}/{quote(norm)}"
        raw = client.raw_get_bytes(url, timeout=15)
        if not raw or len(raw) > 4_000_000 or b"(kicad_sch" not in raw[:1024]:
            return None
        fetched[norm] = raw
        return raw.decode("utf-8", errors="replace")

    root_text = _download_sch(root_rel)
    if root_text is None:
        return None

    # Use local relative loader rooted at root_dir for parse_kicad_sch_tree
    root_name = posixpath.basename(root_rel)

    def _tree_loader(rel_from_root_dir: str) -> Optional[str]:
        joined = posixpath.normpath(posixpath.join(root_dir, rel_from_root_dir)) if root_dir else posixpath.normpath(rel_from_root_dir)
        return _download_sch(joined)

    try:
        sch_data = parse_kicad_sch_tree(root_name, _tree_loader)
        ok, ratio, _ = match_schematic_to_board(board, sch_data, min_match_ratio=0.60)
    except Exception:
        return None

    if not ok:
        return None

    # Store files relative to root_dir so local parse_kicad_sch_file resolves Sheetfiles cleanly
    rel_files: Dict[str, bytes] = {}
    for repo_path, data in fetched.items():
        if root_dir and repo_path.startswith(root_dir + "/"):
            rel_sub = repo_path[len(root_dir) + 1 :]
        elif not root_dir:
            rel_sub = repo_path
        else:
            # Handle ../ child sheets safely by flattening or keeping relative to root
            rel_sub = posixpath.relpath(repo_path, root_dir) if root_dir else repo_path
            if rel_sub.startswith(".."):
                rel_sub = posixpath.basename(repo_path)
        rel_files[rel_sub] = data

    return True, ratio, root_name, rel_files


def evaluate_candidate_board(
    client: RateLimitedClient,
    cand: Dict[str, Any],
    raw_dir: Path,
    locked_shas: Set[str],
    locked_fps: Set[str],
) -> Optional[Tuple[Dict[str, Any], bytes, Path, Optional[Tuple[str, Dict[str, bytes]]]]]:
    repo = cand["repo"]
    branch = cand["branch"]
    rel_path = cand["path"]
    raw_url = f"https://raw.githubusercontent.com/{repo}/{quote(branch)}/{quote(rel_path)}"
    content = client.raw_get_bytes(raw_url, timeout=22)
    if not content:
        return None
    if not (5_000 <= len(content) <= 15_000_000) or b"(kicad_pcb" not in content[:1024]:
        return None

    sha256 = hashlib.sha256(content).hexdigest()
    if sha256 in locked_shas:
        return None

    safe_repo = re.sub(r"[^a-zA-Z0-9._-]", "_", repo)
    safe_stem = re.sub(r"[^a-zA-Z0-9._-]", "_", Path(rel_path).stem)[:44]
    board_id = f"{safe_repo}__{safe_stem}__{sha256[:8]}"
    out_path = raw_dir / f"{board_id}.kicad_pcb"

    try:
        text = content.decode("utf-8", errors="replace")
        board = parse_kicad_pcb_text_v2(text, board_id=board_id, source_path=raw_url)
    except Exception:
        return None

    ok, med_dist = _passes_anti_trash_filter(board)
    if not ok:
        return None

    struct_fp = compute_structural_fingerprint(board)
    if struct_fp in locked_fps:
        return None

    ics = [c for c in board.components if c.category == "IC" and c.pin_count >= 4 and not c.dnp]
    passives = [c for c in board.components if c.category in ("R", "C", "L", "FB", "XTAL", "TVS") and not c.dnp]
    cat_counts = Counter(c.category for c in board.components if not c.dnp)

    sch_bundle = fetch_and_match_schematic(
        client,
        repo=repo,
        branch=branch,
        pcb_rel_path=rel_path,
        board=board,
        root_sch_override=cand.get("root_sch_path"),
        all_sch_sizes=cand.get("all_sch_sizes"),
    )

    sch_matched = sch_bundle is not None
    sch_ratio = sch_bundle[1] if sch_bundle else 0.0
    sch_root_name = sch_bundle[2] if sch_bundle else None
    sch_payload = (sch_root_name, sch_bundle[3]) if sch_bundle else None

    rec = {
        "board_id": board_id,
        "repo": repo,
        "org": repo.split("/")[0].lower(),
        "branch": branch,
        "path": rel_path,
        "local_file": str(out_path.relative_to(LAB_ROOT)).replace("\\", "/"),
        "license_spdx": cand["license_spdx"],
        "stars": cand["stars"],
        "domain_tags": cand["domain_tags"],
        "sha256": sha256,
        "struct_fingerprint": struct_fp,
        "kicad_version": board.kicad_version,
        "num_footprints": len(board.components),
        "num_ics": len(ics),
        "num_passives": len(passives),
        "num_nets": len(board.nets),
        "num_segments": board.num_segments,
        "num_vias": board.num_vias,
        "num_zones": board.num_zones,
        "routed_net_ratio": round(board.routed_net_ratio, 4),
        "median_passive_ic_mm": round(med_dist, 2),
        "board_w_mm": round(board.board_w_mm, 1),
        "board_h_mm": round(board.board_h_mm, 1),
        "category_counts": dict(cat_counts),
        "is_v1_seed": False,
        "sch_matched": sch_matched,
        "sch_match_ratio": sch_ratio,
        "sch_root_file": f"data/raw_v2_sch/{board_id}/{sch_root_name}" if sch_matched and sch_root_name else None,
        "sch_local_files": [f"data/raw_v2_sch/{board_id}/{k}" for k in sorted(sch_bundle[3].keys())] if sch_bundle else [],
    }
    return rec, content, out_path, sch_payload


def save_sch_bundle(board_id: str, sch_root_name: str, files: Dict[str, bytes]) -> None:
    base = LAB_ROOT / "data" / "raw_v2_sch" / board_id
    base.mkdir(parents=True, exist_ok=True)
    for rel_sub, data in files.items():
        clean_sub = rel_sub.lstrip("/").replace("..", "__")
        target = (base / clean_sub).resolve()
        try:
            target.relative_to(base.resolve())
        except ValueError:
            target = base / Path(clean_sub).name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def make_v2_zero_leakage_splits(
    boards: List[Dict[str, Any]],
    v1_train_ids: Set[str],
    v1_val_ids: Set[str],
    v1_test_ids: Set[str],
    v1_test_repos: Set[str],
    seed: int = 42,
) -> Dict[str, Any]:
    """Group by connected components of (repo.lower(), struct_fingerprint).

    Pins v1_test_68 -> test, v1_train -> train, v1_val -> val (test pin wins on any conflict),
    so BOTH v1 and v2 models are 100% blind to every board in v2_test!
    """
    parent = list(range(len(boards)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_repo: Dict[str, List[int]] = defaultdict(list)
    by_fp: Dict[str, List[int]] = defaultdict(list)
    for idx, b in enumerate(boards):
        by_repo[b["repo"].lower()].append(idx)
        by_fp[b["struct_fingerprint"]].append(idx)

    for idxs in by_repo.values():
        for j in idxs[1:]:
            union(idxs[0], j)
    for idxs in by_fp.values():
        for j in idxs[1:]:
            union(idxs[0], j)

    comps: Dict[int, List[int]] = defaultdict(list)
    for idx in range(len(boards)):
        comps[find(idx)].append(idx)

    v1_train_repos = {b["repo"].lower() for b in boards if b["board_id"] in v1_train_ids}
    v1_val_repos = {b["repo"].lower() for b in boards if b["board_id"] in v1_val_ids}

    total = len(boards)
    targets = {"train": 0.76 * total, "val": 0.12 * total, "test": 0.12 * total}
    counts = {"train": 0, "val": 0, "test": 0}
    split_boards: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    split_repos: Dict[str, Set[str]] = {"train": set(), "val": set(), "test": set()}

    other_cids: List[int] = []
    for cid in sorted(comps.keys()):
        idxs = comps[cid]
        has_test = any(
            boards[i]["board_id"] in v1_test_ids
            or boards[i]["repo"].lower() in v1_test_repos
            or boards[i]["repo"].lower() == "lukevassallo/rl_pcb"
            for i in idxs
        )
        has_val = any(
            boards[i]["board_id"] in v1_val_ids or boards[i]["repo"].lower() in v1_val_repos
            for i in idxs
        )
        has_train = any(
            boards[i]["board_id"] in v1_train_ids or boards[i]["repo"].lower() in v1_train_repos
            for i in idxs
        )
        pinned: Optional[str] = None
        if has_test:
            pinned = "test"
        elif has_val:
            pinned = "val"
        elif has_train:
            pinned = "train"

        if pinned is not None:
            for i in idxs:
                b = boards[i]
                split_boards[pinned].append(b["board_id"])
                split_repos[pinned].add(b["repo"])
                counts[pinned] += 1
        else:
            other_cids.append(cid)

    rng = random.Random(seed)
    rng.shuffle(other_cids)
    other_cids.sort(key=lambda c: (-len(comps[c]), rng.random()))

    for cid in other_cids:
        n = len(comps[cid])
        best_split = max(
            ("train", "val", "test"),
            key=lambda s: (targets[s] - counts[s]) / max(targets[s], 1.0),
        )
        for i in comps[cid]:
            b = boards[i]
            split_boards[best_split].append(b["board_id"])
            split_repos[best_split].add(b["repo"])
        counts[best_split] += n

    return {
        "seed": seed,
        "total_boards": total,
        "total_repos": len({b["repo"].lower() for b in boards}),
        "split_board_counts": counts,
        "split_repo_counts": {k: len(v) for k, v in split_repos.items()},
        "v1_test_68_board_ids": sorted(v1_test_ids),
        "board_splits": split_boards,
        "repo_splits": {k: sorted(v) for k, v in split_repos.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="P1: Collect 5,000 KiCad boards + .kicad_sch for v2.")
    parser.add_argument("--target", type=int, default=5000)
    parser.add_argument("--max-per-repo", type=int, default=6)
    parser.add_argument("--max-per-org", type=int, default=30)
    parser.add_argument("--tree-workers", type=int, default=12)
    parser.add_argument("--dl-workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-v1-sch-backfill", action="store_true")
    args = parser.parse_args()

    raw_v2_dir = LAB_ROOT / "data" / "raw_v2"
    raw_v2_dir.mkdir(parents=True, exist_ok=True)
    manifest_v2_path = LAB_ROOT / "data" / "manifest_v2.json"
    splits_v2_path = LAB_ROOT / "data" / "splits_v2.json"
    crawl_state_path = LAB_ROOT / "data" / "crawl_state_v2.json"

    v1_manifest = json.loads((LAB_ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    v1_splits = json.loads((LAB_ROOT / "data" / "splits.json").read_text(encoding="utf-8"))
    v1_train_ids: Set[str] = set(v1_splits["board_splits"]["train"])
    v1_val_ids: Set[str] = set(v1_splits["board_splits"]["val"])
    v1_test_ids: Set[str] = set(v1_splits["board_splits"]["test"])
    v1_test_repos: Set[str] = {r.lower() for r in v1_splits["repo_splits"]["test"]}
    locked_repos: Set[str] = set(v1_test_repos) | {"lukevassallo/rl_pcb"}

    # Compute locked SHA-256 & structural fingerprints from v1_test_68 and RL_PCB
    locked_shas: Set[str] = set()
    locked_fps: Set[str] = set()
    for rec in v1_manifest["boards"]:
        if rec["board_id"] in v1_test_ids or rec["repo"].lower() in v1_test_repos:
            locked_shas.add(rec["sha256"])
            b = parse_kicad_pcb_v2(LAB_ROOT / rec["local_file"], rec["board_id"])
            locked_fps.add(compute_structural_fingerprint(b))

    rl_dir = LAB_ROOT / "data" / "external_val" / "rl_pcb"
    for p in sorted(rl_dir.glob("*.kicad_pcb")):
        raw_b = p.read_bytes()
        locked_shas.add(hashlib.sha256(raw_b).hexdigest())
        b = parse_kicad_pcb_v2(p, p.stem)
        locked_fps.add(compute_structural_fingerprint(b))

    print(
        f"[lock] Locked {len(locked_repos)} repos, {len(locked_shas)} SHAs, {len(locked_fps)} structural FPs",
        flush=True,
    )

    token = get_gh_token()
    client = RateLimitedClient(
        api_session=make_session(token=token, pool_size=32),
        raw_session=make_session(token=None, pool_size=32),
    )

    accepted: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    seen_sha: Set[str] = set()
    seen_fp: Set[str] = set()
    seen_repo_cnt: Counter = Counter()
    seen_org_cnt: Counter = Counter()

    def _save_manifest() -> None:
        n_sch = sum(1 for b in accepted if b.get("sch_matched"))
        lic_dist = Counter(r["license_spdx"] for r in accepted)
        dom_dist = Counter(tag for r in accepted for tag in r.get("domain_tags", []))
        payload = {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "total_boards": len(accepted),
            "sch_matched_boards": n_sch,
            "unique_repos": len({r["repo"].lower() for r in accepted}),
            "unique_orgs": len({r["org"] for r in accepted}),
            "license_distribution": dict(lic_dist),
            "domain_tag_distribution": dict(dom_dist),
            "boards": accepted,
        }
        tmp = manifest_v2_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, manifest_v2_path)
        update_status_v2(
            stage="P1_collect",
            boards_collected=len(accepted),
            sch_matched=n_sch,
            current_exp="crawl_5000",
            metrics_snapshot={
                "target": args.target,
                "unique_repos": payload["unique_repos"],
                "sch_matched": n_sch,
            },
        )

    # Load existing manifest_v2.json if resuming
    if manifest_v2_path.exists():
        prev = json.loads(manifest_v2_path.read_text(encoding="utf-8"))
        for rec in prev.get("boards", []):
            if not (LAB_ROOT / rec["local_file"]).exists():
                continue
            bid = rec["board_id"]
            if bid in seen_ids:
                continue
            seen_ids.add(bid)
            seen_sha.add(rec["sha256"])
            seen_fp.add(rec["struct_fingerprint"])
            seen_repo_cnt[rec["repo"].lower()] += 1
            seen_org_cnt[rec.get("org", rec["repo"].split("/")[0].lower())] += 1
            accepted.append(rec)
        print(f"[resume] Loaded {len(accepted)} boards from manifest_v2.json", flush=True)

    # Step 1: Ensure all 450 v1 seed boards are included (and backfill .kicad_sch if not yet attempted)
    v1_added = 0
    v1_to_backfill: List[Dict[str, Any]] = []
    for rec in v1_manifest["boards"]:
        bid = rec["board_id"]
        if bid in seen_ids:
            continue
        p = LAB_ROOT / rec["local_file"]
        if not p.exists():
            continue
        b = parse_kicad_pcb_v2(p, bid)
        fp = compute_structural_fingerprint(b)
        is_test_seed = bid in v1_test_ids or rec["repo"].lower() in v1_test_repos
        # If a v1 train/val board collides with locked_fps, move/mark it cleanly (never drop v1_test_68!)
        if not is_test_seed and fp in locked_fps:
            # Union-find will still group it safely into test if needed, keep record
            pass
        new_rec = dict(rec)
        new_rec["org"] = rec["repo"].split("/")[0].lower()
        new_rec["struct_fingerprint"] = fp
        new_rec["is_v1_seed"] = True
        new_rec["is_v1_test_68"] = bid in v1_test_ids
        new_rec["sch_matched"] = False
        new_rec["sch_match_ratio"] = 0.0
        new_rec["sch_root_file"] = None
        new_rec["sch_local_files"] = []
        new_rec["sch_checked"] = False
        accepted.append(new_rec)
        seen_ids.add(bid)
        seen_sha.add(rec["sha256"])
        seen_fp.add(fp)
        seen_repo_cnt[rec["repo"].lower()] += 1
        seen_org_cnt[new_rec["org"]] += 1
        v1_added += 1

    if v1_added:
        print(f"[seed] Imported {v1_added} v1 seed boards (total={len(accepted)})", flush=True)
        _save_manifest()

    if not args.skip_v1_sch_backfill:
        v1_to_backfill = [r for r in accepted if r.get("is_v1_seed") and not r.get("sch_checked")]
        if v1_to_backfill:
            print(f"[seed-sch] Backfilling co-located .kicad_sch for {len(v1_to_backfill)} v1 seed boards...", flush=True)

            def _backfill_one(rec: Dict[str, Any]) -> Tuple[str, Optional[Tuple[bool, float, str, Dict[str, bytes]]]]:
                p = LAB_ROOT / rec["local_file"]
                b = parse_kicad_pcb_v2(p, rec["board_id"])
                res = fetch_and_match_schematic(
                    client,
                    repo=rec["repo"],
                    branch=rec["branch"],
                    pcb_rel_path=rec["path"],
                    board=b,
                )
                return rec["board_id"], res

            by_bid = {r["board_id"]: r for r in accepted}
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.dl_workers) as ex:
                for bid, res in ex.map(_backfill_one, v1_to_backfill):
                    r = by_bid[bid]
                    r["sch_checked"] = True
                    if res is not None:
                        _, ratio, root_name, files = res
                        save_sch_bundle(bid, root_name, files)
                        r["sch_matched"] = True
                        r["sch_match_ratio"] = ratio
                        r["sch_root_file"] = f"data/raw_v2_sch/{bid}/{root_name}"
                        r["sch_local_files"] = [f"data/raw_v2_sch/{bid}/{k}" for k in sorted(files.keys())]
            n_v1_sch = sum(1 for r in accepted if r.get("is_v1_seed") and r.get("sch_matched"))
            print(f"[seed-sch] Matched {n_v1_sch} v1 seed schematics.", flush=True)
            _save_manifest()

    # Step 2: Load or build candidate repository pool via adaptive search
    crawl_state: Dict[str, Any] = {"completed_queries": [], "inspected_repos": [], "repos": {}}
    if crawl_state_path.exists():
        crawl_state = json.loads(crawl_state_path.read_text(encoding="utf-8"))
        print(
            f"[crawl-state] Loaded {len(crawl_state['repos'])} candidate repos, "
            f"{len(crawl_state['inspected_repos'])} inspected",
            flush=True,
        )

    completed_queries: Set[str] = set(crawl_state.get("completed_queries", []))
    inspected_repos: Set[str] = {r.lower() for r in crawl_state.get("inspected_repos", [])}
    repo_pool: Dict[str, Dict[str, Any]] = crawl_state.get("repos", {})

    def _save_crawl_state() -> None:
        tmp = crawl_state_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(
                {
                    "completed_queries": sorted(completed_queries),
                    "inspected_repos": sorted(inspected_repos),
                    "repos": repo_pool,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        os.replace(tmp, crawl_state_path)

    # Build ordered search plan in waves so we start crawling quickly AND can expand if needed
    search_waves: List[List[Tuple[str, str, str, str, str]]] = [
        # Wave 1: Open-hardware orgs + starred domain queries (highest yield & sch match!)
        [
            (org_q, dom, org_q, "2014-01-01", "2026-12-31")
            for dom, org_q in OPEN_HW_ORGS
        ]
        + [
            (f"dom:{q}|stars>=1", dom, f"{q} stars:>=1", "2015-01-01", "2026-12-31")
            for dom, q in DOMAIN_QUERIES
        ],
        # Wave 2: Broad starred slices (>=20, 5..19, 1..4)
        [
            (f"broad:{q}|{star_w}", dom, f"{q} {star_w}", "2016-01-01", "2026-12-31")
            for star_w in STAR_WINDOWS
            for dom, q in BROAD_QUERIES
        ],
        # Wave 3: Targeted domain stars:0 (only if needed)
        [
            (f"dom0:{q}|stars:0", dom, f"{q} stars:0", "2018-01-01", "2026-12-31")
            for dom, q in DOMAIN_QUERIES
        ],
        # Wave 4: Broad stars:0 across years (fallback if still < target)
        [
            (f"broad0:{q}|stars:0|{y}", dom, f"{q} stars:0", f"{y}-01-01", f"{y}-12-31")
            for y in ("2026", "2025", "2024", "2023", "2022", "2021", "2020", "2019", "2018")
            for dom, q in BROAD_QUERIES[:3]
        ],
    ]

    rng = random.Random(args.seed)
    t0 = time.time()

    for wave_idx, wave_tasks in enumerate(search_waves, 1):
        if len(accepted) >= args.target:
            break

        # Wave 2: Code Search (guaranteed .kicad_pcb repos!) + Broad starred repo slices
        code_wave_pending = [b for b in CODE_SIZE_BUCKETS if f"codesearch:{b[0]}..{b[1]}" not in completed_queries]
        if wave_idx == 2 and code_wave_pending:
            print(f"[wave 2-code] Running {len(code_wave_pending)} code_search size buckets...", flush=True)
            t_cs = time.time()
            for lo_b, hi_b in code_wave_pending:
                ckey = f"codesearch:{lo_b}..{hi_b}"
                added = search_code_pcb_bucket(client, lo_b, hi_b, repo_pool, locked_repos, max_pages=5)
                completed_queries.add(ckey)
                print(
                    f"[code_search] ({time.time()-t_cs:5.1f}s) size:{lo_b}..{hi_b:<9d} +{added:4d} -> pool={len(repo_pool)}",
                    flush=True,
                )
                _save_crawl_state()

        pending_q = [t for t in wave_tasks if t[0] not in completed_queries]
        if pending_q:
            print(f"[wave {wave_idx}] Running {len(pending_q)} search queries...", flush=True)
            t_search = time.time()
            for qkey, dom, qstr, d1, d2 in pending_q:
                added = search_query_adaptive(
                    client, dom, qstr, d1, d2, repo_pool, locked_repos, max_pages=10
                )
                completed_queries.add(qkey)
                print(
                    f"[search w{wave_idx}] ({time.time()-t_search:5.1f}s) {qkey:36s} +{added:4d} -> pool={len(repo_pool)}",
                    flush=True,
                )
                if len(completed_queries) % 5 == 0:
                    _save_crawl_state()
            _save_crawl_state()

        # Crawl all currently uninspected candidate repos in repo_pool (prioritize guaranteed-PCB + SPDX!)
        cand_repos = [
            r for r in repo_pool.values()
            if r["full_name"].lower() not in inspected_repos
            and r["full_name"].lower() not in locked_repos
            and seen_repo_cnt[r["full_name"].lower()] < args.max_per_repo
            and seen_org_cnt[r["full_name"].split("/")[0].lower()] < args.max_per_org
        ]
        cand_repos.sort(
            key=lambda r: (
                0 if r.get("has_known_pcb") else 1,
                0 if (r.get("license") or {}).get("spdx_id") in ALLOWED_SPDX_V2 else 1,
                -len(r.get("domain_tags", [])),
                -min(int(r.get("stars", 0)), 300),
                rng.random(),
            )
        )
        print(
            f"[crawl w{wave_idx}] Inspecting {len(cand_repos)} uninspected candidate repos (accepted={len(accepted)}/{args.target})...",
            flush=True,
        )

        chunk_size = 48
        since_ckpt = 0

        for i in range(0, len(cand_repos), chunk_size):
            if len(accepted) >= args.target:
                break
            chunk = [
                r for r in cand_repos[i : i + chunk_size]
                if seen_repo_cnt[r["full_name"].lower()] < args.max_per_repo
                and seen_org_cnt[r["full_name"].split("/")[0].lower()] < args.max_per_org
            ]
            if not chunk:
                continue

            cand_files: List[Dict[str, Any]] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.tree_workers) as ex:
                futs = {
                    ex.submit(discover_pcb_and_sch_in_repo, client, r, args.max_per_repo): r["full_name"].lower()
                    for r in chunk
                }
                for fut in concurrent.futures.as_completed(futs):
                    rname = futs[fut]
                    inspected_repos.add(rname)
                    try:
                        found = fut.result()
                        if found:
                            cand_files.extend(found)
                    except Exception:
                        pass

            if cand_files:
                with concurrent.futures.ThreadPoolExecutor(max_workers=args.dl_workers) as ex:
                    futs = [
                        ex.submit(
                            evaluate_candidate_board,
                            client,
                            c,
                            raw_v2_dir,
                            locked_shas,
                            locked_fps,
                        )
                        for c in cand_files
                    ]
                    for fut in concurrent.futures.as_completed(futs):
                        try:
                            item = fut.result()
                        except Exception:
                            item = None
                        if item is None:
                            continue
                        rec, content, out_path, sch_payload = item
                        rl = rec["repo"].lower()
                        org = rec["org"]
                        if len(accepted) >= args.target:
                            continue
                        if rec["sha256"] in seen_sha or rec["struct_fingerprint"] in seen_fp:
                            continue
                        if seen_repo_cnt[rl] >= args.max_per_repo or seen_org_cnt[org] >= args.max_per_org:
                            continue

                        out_path.write_bytes(content)
                        if sch_payload is not None:
                            save_sch_bundle(rec["board_id"], sch_payload[0], sch_payload[1])
                        seen_ids.add(rec["board_id"])
                        seen_sha.add(rec["sha256"])
                        seen_fp.add(rec["struct_fingerprint"])
                        seen_repo_cnt[rl] += 1
                        seen_org_cnt[org] += 1
                        accepted.append(rec)
                        since_ckpt += 1

                        if since_ckpt >= 50:
                            _save_manifest()
                            _save_crawl_state()
                            since_ckpt = 0

            n_sch = sum(1 for b in accepted if b.get("sch_matched"))
            print(
                f"[progress] boards={len(accepted):4d}/{args.target} | sch_matched={n_sch:4d} "
                f"| inspected_repos={len(inspected_repos):5d} | {time.time()-t0:6.1f}s",
                flush=True,
            )

        _save_manifest()
        _save_crawl_state()

    # Wave 5: Deep interleaved IC/Package Code Search + ultra-fine size slices
    if len(accepted) < args.target:
        ic_keywords = [
            "stm32", "esp32", "rp2040", "nrf52", "atmega", "samd",
            "qfn", "lqfp", "tssop", "soic", "sot-23-5", "bga",
            "tps5", "tps6", "mp15", "mp23", "lm25", "bq2", "sy8",
            "ch340", "cp210", "ft232", "usblc", "tja105", "max485", "lan87",
            "opa", "ina2", "ads1", "mcp3", "ad7",
            "sx12", "nrf24", "ublox", "mpu6", "lsm6", "bmi", "bme2", "vl53",
            "pcm", "ak4", "ak5", "tlv320", "cs43", "wm89", "ice40",
        ]
        deep_code_plan: List[Tuple[str, str, int, int, int, int]] = []
        for kw in ic_keywords:
            deep_code_plan.append((f"ickw:{kw}:p1", kw, 15_000, 383_000, 1, 10))
        # Ultra-fine 3KB size slices for additional unique routed boards
        for lo_b in range(40_000, 370_000, 3_000):
            deep_code_plan.append((f"fine3k:{lo_b}..{lo_b+2999}", "segment", lo_b, lo_b + 2999, 1, 10))

        pending_deep = [x for x in deep_code_plan if x[0] not in completed_queries]
        batch_sz = 5
        for b_start in range(0, len(pending_deep), batch_sz):
            if len(accepted) >= args.target:
                break
            sub_plan = pending_deep[b_start : b_start + batch_sz]
            t_cs = time.time()
            for ckey, kw, lo_b, hi_b, spage, mpages in sub_plan:
                added = search_code_pcb_bucket(
                    client, lo_b, hi_b, repo_pool, locked_repos,
                    max_pages=mpages, keyword=kw, start_page=spage,
                )
                completed_queries.add(ckey)
                print(
                    f"[deep_code] ({time.time()-t_cs:5.1f}s) {ckey:38s} +{added:4d} -> pool={len(repo_pool)}",
                    flush=True,
                )
            _save_crawl_state()

            cand_repos = [
                r for r in repo_pool.values()
                if r["full_name"].lower() not in inspected_repos
                and r["full_name"].lower() not in locked_repos
                and ((r.get("license") or {}).get("spdx_id") in ALLOWED_SPDX_V2 or (r.get("license") or {}).get("spdx_id") == "NOASSERTION")
                and seen_repo_cnt[r["full_name"].lower()] < args.max_per_repo
                and seen_org_cnt[r["full_name"].split("/")[0].lower()] < args.max_per_org
            ]
            cand_repos.sort(
                key=lambda r: (
                    0 if r.get("has_known_pcb") else 1,
                    0 if (r.get("license") or {}).get("spdx_id") in ALLOWED_SPDX_V2 else 1,
                    -min(int(r.get("stars", 0)), 300),
                    rng.random(),
                )
            )
            print(
                f"[crawl w5] Inspecting {len(cand_repos)} uninspected repos (accepted={len(accepted)}/{args.target})...",
                flush=True,
            )
            since_ckpt = 0
            for i in range(0, len(cand_repos), 48):
                if len(accepted) >= args.target:
                    break
                chunk = [
                    r for r in cand_repos[i : i + 48]
                    if seen_repo_cnt[r["full_name"].lower()] < args.max_per_repo
                    and seen_org_cnt[r["full_name"].split("/")[0].lower()] < args.max_per_org
                ]
                if not chunk:
                    continue
                cand_files: List[Dict[str, Any]] = []
                with concurrent.futures.ThreadPoolExecutor(max_workers=args.tree_workers) as ex:
                    futs = {
                        ex.submit(discover_pcb_and_sch_in_repo, client, r, args.max_per_repo): r["full_name"].lower()
                        for r in chunk
                    }
                    for fut in concurrent.futures.as_completed(futs):
                        rname = futs[fut]
                        inspected_repos.add(rname)
                        try:
                            found = fut.result()
                            if found:
                                cand_files.extend(found)
                        except Exception:
                            pass
                if cand_files:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=args.dl_workers) as ex:
                        futs = [
                            ex.submit(
                                evaluate_candidate_board,
                                client,
                                c,
                                raw_v2_dir,
                                locked_shas,
                                locked_fps,
                            )
                            for c in cand_files
                        ]
                        for fut in concurrent.futures.as_completed(futs):
                            try:
                                item = fut.result()
                            except Exception:
                                item = None
                            if item is None:
                                continue
                            rec, content, out_path, sch_payload = item
                            rl = rec["repo"].lower()
                            org = rec["org"]
                            if len(accepted) >= args.target:
                                continue
                            if rec["sha256"] in seen_sha or rec["struct_fingerprint"] in seen_fp:
                                continue
                            if seen_repo_cnt[rl] >= args.max_per_repo or seen_org_cnt[org] >= args.max_per_org:
                                continue
                            out_path.write_bytes(content)
                            if sch_payload is not None:
                                save_sch_bundle(rec["board_id"], sch_payload[0], sch_payload[1])
                            seen_ids.add(rec["board_id"])
                            seen_sha.add(rec["sha256"])
                            seen_fp.add(rec["struct_fingerprint"])
                            seen_repo_cnt[rl] += 1
                            seen_org_cnt[org] += 1
                            accepted.append(rec)
                            since_ckpt += 1
                            if since_ckpt >= 50:
                                _save_manifest()
                                _save_crawl_state()
                                since_ckpt = 0
                n_sch = sum(1 for b in accepted if b.get("sch_matched"))
                print(
                    f"[progress w5] boards={len(accepted):4d}/{args.target} | sch_matched={n_sch:4d} "
                    f"| inspected_repos={len(inspected_repos):5d} | {time.time()-t0:6.1f}s",
                    flush=True,
                )
            _save_manifest()
            _save_crawl_state()

    if len(accepted) > args.target:
        import shutil

        seeds = [b for b in accepted if b.get("is_v1_seed")]
        non_seeds = [b for b in accepted if not b.get("is_v1_seed")]
        keep_n = max(0, args.target - len(seeds))
        for ex in non_seeds[keep_n:]:
            (LAB_ROOT / ex["local_file"]).unlink(missing_ok=True)
            shutil.rmtree(LAB_ROOT / "data" / "raw_v2_sch" / ex["board_id"], ignore_errors=True)
        accepted = seeds + non_seeds[:keep_n]
        _save_manifest()

    splits_v2 = make_v2_zero_leakage_splits(
        accepted, v1_train_ids, v1_val_ids, v1_test_ids, v1_test_repos, seed=args.seed
    )
    splits_v2_path.write_text(json.dumps(splits_v2, indent=2, ensure_ascii=False), encoding="utf-8")

    n_sch = sum(1 for b in accepted if b.get("sch_matched"))
    update_status_v2(
        stage="P1_complete",
        boards_collected=len(accepted),
        sch_matched=n_sch,
        current_exp="splits_v2_generated",
        metrics_snapshot={
            "total_boards": len(accepted),
            "sch_matched": n_sch,
            "splits": splits_v2["split_board_counts"],
        },
    )

    print("\n=== P1 v2 Collection Summary ===", flush=True)
    print(f"Total boards        : {len(accepted)}", flush=True)
    print(f"Schematic matched   : {n_sch}", flush=True)
    print(f"Unique repos        : {splits_v2['total_repos']}", flush=True)
    print(f"Split board counts  : {splits_v2['split_board_counts']}", flush=True)
    print(f"Split repo counts   : {splits_v2['split_repo_counts']}", flush=True)


if __name__ == "__main__":
    main()
