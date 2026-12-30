#!/usr/bin/env python3
"""Native parser & quality curator for LCEDA Pro `.epro` and `.epro2` archives.

Supports:
1. Modern `.epro2` (ZIP containing `project2.json` + `*.epru` dual-JSON lines).
2. Classic `.epro` (ZIP containing `project.json` + `SHEET/*.esch` + `PCB/*.epcb`).

Emits unified `SchGraphIR` JSON with LCSC `Cxxxxx` BOM coverage, named-net ratio,
page summaries, and strict curation quality verdicts so low-quality homework boards
are filtered out before entering the RAG distillation pipeline.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

LCSC_RE = re.compile(r"^C\d{4,9}$", re.IGNORECASE)
ANON_NET_RE = re.compile(r"^(\$1N\d+|NET\d+|N\$\d+|UNCONNECTED.*|)$", re.IGNORECASE)
NON_BOM_PREFIXES = ("TP", "FID", "MH", "H", "GND", "VCC", "FRAME", "LOGO", "NT")
IC_PREFIX_RE = re.compile(r"^(U|IC|Q|M|FPGA|MCU)\d+", re.IGNORECASE)
REF_DESIGNATOR_RE = re.compile(r"^[A-Z]{1,4}\d+[A-Z]?$", re.IGNORECASE)


def _normalize_lcsc(val: Any) -> str | None:
    if not val:
        return None
    s = str(val).strip().upper()
    if LCSC_RE.match(s):
        return s
    m = re.search(r"\b(C\d{4,9})\b", s)
    return m.group(1) if m else None


def _is_special_symbol(ref: str, tags: list[str], title: str) -> bool:
    t_join = " ".join(tags).lower() + " " + title.lower()
    if any(k in t_join for k in ("特殊器件", "跨页", "网络端口", "电源符号", "图框", "off-page", "netport", "gnd", "sheet frame")):
        return True
    if not ref or "?" in ref:
        return True
    if ref.upper().startswith(("FRAME", "TITLE", "BORDER")):
        return True
    return False


def parse_epro2(zip_path: Path) -> dict[str, Any]:
    with zipfile.ZipFile(zip_path, "r") as z:
        names = z.namelist()
        meta: dict[str, Any] = {}
        if "project2.json" in names:
            try:
                meta = json.loads(z.read("project2.json").decode("utf-8", errors="replace"))
            except Exception:
                meta = {}
        epru_files = [n for n in names if n.lower().endswith(".epru")]
        if not epru_files:
            raise ValueError(f"No .epru found inside {zip_path}")

        devices: dict[str, dict[str, Any]] = {}
        sch_pages: dict[str, dict[str, Any]] = {}
        pcb_nets: set[str] = set()
        pcb_vias = 0
        pcb_pad_nets = 0
        pcb_comp_count = 0

        for epru_name in epru_files:
            cur_doc_type: str | None = None
            cur_doc_uuid: str | None = None
            cur_page: dict[str, Any] | None = None

            with z.open(epru_name) as f:
                for raw in f:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if "||" not in line:
                        continue
                    h_s, b_s = line.split("||", 1)
                    b_s = b_s.rstrip("|")
                    try:
                        h = json.loads(h_s)
                    except Exception:
                        continue
                    t = h.get("type")
                    b: dict[str, Any] = {}
                    if b_s:
                        try:
                            parsed_b = json.loads(b_s)
                            if isinstance(parsed_b, dict):
                                b = parsed_b
                        except Exception:
                            b = {}

                    if t == "DOCHEAD":
                        cur_doc_type = b.get("docType")
                        cur_doc_uuid = b.get("uuid")
                        if cur_doc_type == "SCH_PAGE" and cur_doc_uuid:
                            cur_page = sch_pages.setdefault(
                                cur_doc_uuid,
                                {
                                    "uuid": cur_doc_uuid,
                                    "title": "",
                                    "components_raw": {},
                                    "attrs_by_parent": defaultdict(dict),
                                    "wires": 0,
                                    "net_labels": set(),
                                },
                            )
                        else:
                            cur_page = None
                        continue

                    if cur_doc_type == "DEVICE" and t == "META" and cur_doc_uuid:
                        attrs = b.get("attributes") or {}
                        devices[cur_doc_uuid] = {
                            "uuid": cur_doc_uuid,
                            "title": b.get("title") or "",
                            "tags": b.get("tags") or [],
                            "mpn": attrs.get("Manufacturer Part") or attrs.get("MPN") or b.get("title") or "",
                            "manufacturer": attrs.get("Manufacturer") or "",
                            "lcsc": _normalize_lcsc(
                                attrs.get("Supplier Part")
                                or attrs.get("LCSC Part")
                                or attrs.get("LCSC")
                            ),
                            "value": attrs.get("Value") or "",
                            "footprint": attrs.get("Footprint Name") or attrs.get("Package") or "",
                            "add_into_bom": str(attrs.get("Add into BOM", "yes")).lower() != "no",
                        }
                    elif cur_doc_type == "SCH_PAGE" and cur_page is not None:
                        if t == "META":
                            if b.get("title"):
                                cur_page["title"] = b["title"]
                        elif t == "COMPONENT":
                            cid = h.get("id")
                            if cid:
                                cur_page["components_raw"][cid] = {
                                    "id": cid,
                                    "part_id": b.get("partId") or "",
                                    "x": b.get("x"),
                                    "y": b.get("y"),
                                    "rotation": b.get("rotation", 0),
                                    "mirror": bool(b.get("isMirror", False)),
                                }
                        elif t == "ATTR":
                            pid = b.get("parentId")
                            k = b.get("key")
                            v = b.get("value")
                            if pid and k:
                                cur_page["attrs_by_parent"][pid][k] = v
                            elif not pid and k == "@Page Name" and v:
                                cur_page["title"] = cur_page["title"] or str(v)
                        elif t == "WIRE":
                            cur_page["wires"] += 1
                        elif t in ("NET", "NETFLAG", "NETLABEL"):
                            nv = b.get("name") or b.get("net") or b.get("value")
                            if nv:
                                cur_page["net_labels"].add(str(nv).strip())
                    elif cur_doc_type == "PCB":
                        if t == "NET":
                            raw_id = h.get("id", "")
                            try:
                                arr = json.loads(raw_id)
                                if isinstance(arr, list) and len(arr) >= 2 and arr[1]:
                                    pcb_nets.add(str(arr[1]).strip())
                            except Exception:
                                pass
                        elif t == "VIA":
                            pcb_vias += 1
                        elif t == "PAD_NET":
                            pcb_pad_nets += 1
                        elif t == "COMPONENT":
                            pcb_comp_count += 1

    sheets_out = []
    all_bom_comps = []
    seen_refs = set()
    for uid, pg in sch_pages.items():
        page_comps = []
        for cid, cinfo in pg["components_raw"].items():
            amap = pg["attrs_by_parent"].get(cid, {})
            ref = str(amap.get("Designator") or "").strip()
            dev_uuid = str(amap.get("Device") or "").strip()
            dev = devices.get(dev_uuid, {})
            tags = dev.get("tags") or []
            title = dev.get("title") or cinfo["part_id"]
            if _is_special_symbol(ref, tags, title):
                # Capture named power/port net labels from special symbols
                nm = str(amap.get("Name") or "").strip()
                if nm:
                    pg["net_labels"].add(nm)
                continue
            lcsc = _normalize_lcsc(amap.get("Supplier Part") or dev.get("lcsc"))
            val = str(amap.get("Value") or dev.get("value") or amap.get("Name") or dev.get("mpn") or "").strip()
            fp = str(amap.get("Footprint") or dev.get("footprint") or "").strip()
            comp_rec = {
                "ref": ref,
                "mpn": dev.get("mpn") or title,
                "value": val,
                "lcsc": lcsc,
                "manufacturer": dev.get("manufacturer") or "",
                "footprint": fp,
                "tags": tags,
                "x": cinfo["x"],
                "y": cinfo["y"],
                "rotation": cinfo["rotation"],
                "add_into_bom": dev.get("add_into_bom", True),
            }
            page_comps.append(comp_rec)
            if ref not in seen_refs:
                seen_refs.add(ref)
                all_bom_comps.append(comp_rec)

        sheets_out.append(
            {
                "uuid": uid,
                "title": pg["title"] or uid[:8],
                "component_count": len(page_comps),
                "wire_count": pg["wires"],
                "net_labels": sorted(pg["net_labels"]),
                "components": page_comps,
            }
        )

    return _build_ir(
        source_format="lceda_epro2",
        zip_path=zip_path,
        title=meta.get("title") or zip_path.stem,
        editor_version=meta.get("editorVersion") or "",
        sheets=sheets_out,
        all_bom_comps=all_bom_comps,
        pcb_summary={
            "component_count": pcb_comp_count,
            "net_count": len(pcb_nets),
            "via_count": pcb_vias,
            "pad_net_count": pcb_pad_nets,
            "nets": sorted(pcb_nets),
        },
    )


def parse_epro_classic(zip_path: Path) -> dict[str, Any]:
    with zipfile.ZipFile(zip_path, "r") as z:
        names = z.namelist()
        meta = {}
        if "project.json" in names:
            try:
                meta = json.loads(z.read("project.json").decode("utf-8", errors="replace"))
            except Exception:
                meta = {}
        devices: dict[str, dict[str, Any]] = {}
        for dev_id, dinfo in (meta.get("devices") or {}).items():
            attrs = dinfo.get("attributes") or {}
            devices[dev_id] = {
                "title": attrs.get("Name") or dev_id,
                "mpn": attrs.get("Manufacturer Part") or attrs.get("Name") or "",
                "manufacturer": attrs.get("Manufacturer") or "",
                "lcsc": _normalize_lcsc(attrs.get("Supplier Part") or attrs.get("LCSC Part")),
                "value": attrs.get("Value") or "",
                "footprint": attrs.get("Footprint Name") or "",
                "add_into_bom": str(attrs.get("Add into BOM", "yes")).lower() != "no",
                "tags": [],
            }

        sheets_out = []
        all_bom_comps = []
        seen_refs = set()
        esch_files = sorted(n for n in names if n.lower().endswith(".esch"))
        for esch in esch_files:
            comps_raw: dict[str, dict[str, Any]] = {}
            attrs_by_parent: dict[str, dict[str, Any]] = defaultdict(dict)
            wires = 0
            net_labels: set[str] = set()
            for raw in z.read(esch).decode("utf-8", errors="replace").splitlines():
                raw = raw.strip()
                if not raw.startswith("["):
                    continue
                try:
                    rec = json.loads(raw)
                except Exception:
                    continue
                if not isinstance(rec, list) or not rec:
                    continue
                tag = rec[0]
                if tag == "COMPONENT" and len(rec) >= 6:
                    cid = str(rec[1])
                    comps_raw[cid] = {
                        "id": cid,
                        "part_id": str(rec[2]),
                        "x": rec[3],
                        "y": rec[4],
                        "rotation": rec[5],
                    }
                elif tag == "ATTR" and len(rec) >= 5:
                    pid = str(rec[2])
                    k = str(rec[3])
                    v = rec[4]
                    attrs_by_parent[pid][k] = v
                elif tag == "WIRE":
                    wires += 1
                elif tag in ("NET", "NETLABEL", "PORT") and len(rec) >= 3:
                    if rec[2]:
                        net_labels.add(str(rec[2]).strip())

            page_comps = []
            for cid, cinfo in comps_raw.items():
                amap = attrs_by_parent.get(cid, {})
                ref = str(amap.get("Designator") or "").strip()
                dev = devices.get(str(amap.get("Device") or ""), {})
                if _is_special_symbol(ref, dev.get("tags") or [], dev.get("title") or cinfo["part_id"]):
                    nm = str(amap.get("Name") or "").strip()
                    if nm:
                        net_labels.add(nm)
                    continue
                lcsc = _normalize_lcsc(amap.get("Supplier Part") or dev.get("lcsc"))
                rec_out = {
                    "ref": ref,
                    "mpn": str(amap.get("Manufacturer Part") or dev.get("mpn") or cinfo["part_id"]),
                    "value": str(amap.get("Value") or dev.get("value") or ""),
                    "lcsc": lcsc,
                    "manufacturer": str(amap.get("Manufacturer") or dev.get("manufacturer") or ""),
                    "footprint": str(amap.get("Footprint") or dev.get("footprint") or ""),
                    "tags": dev.get("tags") or [],
                    "x": cinfo["x"],
                    "y": cinfo["y"],
                    "rotation": cinfo["rotation"],
                    "add_into_bom": dev.get("add_into_bom", True),
                }
                page_comps.append(rec_out)
                if ref not in seen_refs:
                    seen_refs.add(ref)
                    all_bom_comps.append(rec_out)

            sheets_out.append(
                {
                    "uuid": Path(esch).stem,
                    "title": Path(esch).stem,
                    "component_count": len(page_comps),
                    "wire_count": wires,
                    "net_labels": sorted(net_labels),
                    "components": page_comps,
                }
            )

        pcb_nets: set[str] = set()
        pcb_vias = 0
        pcb_comps = 0
        for epcb in sorted(n for n in names if n.lower().endswith(".epcb")):
            for raw in z.read(epcb).decode("utf-8", errors="replace").splitlines():
                raw = raw.strip()
                if not raw.startswith("["):
                    continue
                try:
                    rec = json.loads(raw)
                except Exception:
                    continue
                if not isinstance(rec, list) or not rec:
                    continue
                if rec[0] == "NET" and len(rec) >= 2 and rec[1]:
                    pcb_nets.add(str(rec[1]).strip())
                elif rec[0] == "VIA":
                    pcb_vias += 1
                elif rec[0] == "COMPONENT":
                    pcb_comps += 1

    return _build_ir(
        source_format="lceda_epro",
        zip_path=zip_path,
        title=(meta.get("config") or {}).get("title") or zip_path.stem,
        editor_version=str(meta.get("editorVersion") or ""),
        sheets=sheets_out,
        all_bom_comps=all_bom_comps,
        pcb_summary={
            "component_count": pcb_comps,
            "net_count": len(pcb_nets),
            "via_count": pcb_vias,
            "pad_net_count": 0,
            "nets": sorted(pcb_nets),
        },
    )


def _build_ir(
    *,
    source_format: str,
    zip_path: Path,
    title: str,
    editor_version: str,
    sheets: list[dict[str, Any]],
    all_bom_comps: list[dict[str, Any]],
    pcb_summary: dict[str, Any],
) -> dict[str, Any]:
    bom_active = [
        c for c in all_bom_comps
        if c.get("add_into_bom", True)
        and REF_DESIGNATOR_RE.match(c["ref"])
        and not any(c["ref"].upper().startswith(p) for p in NON_BOM_PREFIXES)
    ]
    n_bom = len(bom_active)
    n_lcsc = sum(1 for c in bom_active if c.get("lcsc"))
    n_ic = sum(1 for c in bom_active if IC_PREFIX_RE.match(c["ref"]))
    lcsc_cov = (n_lcsc / n_bom) if n_bom > 0 else 0.0

    all_nets = set(pcb_summary.get("nets") or [])
    for s in sheets:
        all_nets.update(s.get("net_labels") or [])
    named_nets = [n for n in all_nets if not ANON_NET_RE.match(n)]
    named_ratio = (len(named_nets) / len(all_nets)) if all_nets else 0.0
    total_wires = sum(s["wire_count"] for s in sheets)

    # Strict curation filter (eliminate low-quality homework / empty boards)
    reject_reasons: list[str] = []
    if n_bom < 12:
        reject_reasons.append(f"too_few_bom_components({n_bom}<12)")
    if n_ic < 1:
        reject_reasons.append("no_ic_found")
    if lcsc_cov < 0.70:
        reject_reasons.append(f"low_lcsc_bom_coverage({lcsc_cov:.2%}<70%)")
    if named_ratio < 0.25:
        reject_reasons.append(f"low_named_net_ratio({named_ratio:.2%}<25%)")
    if total_wires == 0 and pcb_summary.get("pad_net_count", 0) == 0:
        reject_reasons.append("no_connectivity_wires_or_padnets")

    score = 0.0
    score += min(30.0, (n_bom / 60.0) * 30.0)
    score += min(30.0, lcsc_cov * 30.0)
    score += min(20.0, named_ratio * 25.0)
    score += min(10.0, (n_ic / 5.0) * 10.0)
    score += 10.0 if pcb_summary.get("via_count", 0) > 0 else (5.0 if total_wires > 20 else 0.0)

    return {
        "schema_version": "lceda_sch_graph_ir_v1",
        "source_format": source_format,
        "file": str(zip_path),
        "title": title,
        "editor_version": editor_version,
        "metrics": {
            "sheet_count": len(sheets),
            "bom_component_count": n_bom,
            "ic_count": n_ic,
            "lcsc_part_count": n_lcsc,
            "lcsc_bom_coverage": round(lcsc_cov, 4),
            "total_net_count": len(all_nets),
            "named_net_count": len(named_nets),
            "named_net_ratio": round(named_ratio, 4),
            "total_wire_count": total_wires,
            "pcb_via_count": pcb_summary.get("via_count", 0),
        },
        "curation": {
            "pass_curation": len(reject_reasons) == 0,
            "quality_score": round(score, 2),
            "reject_reasons": reject_reasons,
        },
        "sheets": sheets,
        "pcb_summary": {
            "component_count": pcb_summary["component_count"],
            "net_count": pcb_summary["net_count"],
            "via_count": pcb_summary["via_count"],
            "pad_net_count": pcb_summary["pad_net_count"],
            "named_nets_sample": sorted(named_nets)[:40],
        },
    }


def parse_lceda_archive(path: Path) -> dict[str, Any]:
    with zipfile.ZipFile(path, "r") as z:
        names = set(z.namelist())
    if "project2.json" in names or any(n.lower().endswith(".epru") for n in names):
        return parse_epro2(path)
    if "project.json" in names or any(n.lower().endswith(".esch") for n in names):
        return parse_epro_classic(path)
    raise ValueError(f"Unrecognized LCEDA archive layout: {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Parse LCEDA .epro/.epro2 into SchGraphIR and evaluate curation quality.")
    ap.add_argument("input", type=Path, help="Path to .epro or .epro2 archive")
    ap.add_argument("-o", "--output", type=Path, help="Optional output JSON path")
    args = ap.parse_args()

    ir = parse_lceda_archive(args.input)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(ir, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    m = ir["metrics"]
    c = ir["curation"]
    print(
        f"[{ir['source_format']}] {ir['title']} | sheets={m['sheet_count']} bom={m['bom_component_count']} "
        f"ic={m['ic_count']} lcsc={m['lcsc_part_count']}/{m['bom_component_count']} ({m['lcsc_bom_coverage']:.1%}) "
        f"named_nets={m['named_net_count']}/{m['total_net_count']} ({m['named_net_ratio']:.1%}) "
        f"vias={m['pcb_via_count']} | score={c['quality_score']} pass={c['pass_curation']} reasons={c['reject_reasons']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
