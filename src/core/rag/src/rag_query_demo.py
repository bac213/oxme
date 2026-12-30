"""Quick local BM25 search over merged GPT-6.3A Paired Submodule RAG & Design Scheme RAG libraries."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

RAG_LAB = Path(r"e:\rwkk\tools\pcb-rag-judge-lab")


def _tokenize(text: str) -> List[str]:
    text = text.lower()
    tokens = re.findall(r"[a-z0-9_+\-\.]{2,}", text)
    cjk = re.findall(r"[\u4e00-\u9fff]", text)
    tokens.extend(cjk)
    for i in range(len(cjk) - 1):
        tokens.append(cjk[i] + cjk[i + 1])
    return tokens


def search_rag(kind: str, query: str, top_k: int = 5, min_grade: float = 0.0) -> List[Dict[str, Any]]:
    fname = "paired_submodule_rag.jsonl" if kind == "submodule" else "design_scheme_rag.jsonl"
    path = RAG_LAB / "outputs" / fname
    if not path.exists():
        raise FileNotFoundError(path)
    docs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        grade = float(r.get("pcb_grade", r.get("scheme_engineering_grade", 0.0)))
        if grade < min_grade:
            continue
        blob = " ".join([
            str(r.get("family_auto", "")),
            str(r.get("fine_topology_type", "")),
            str(r.get("subcircuit_title", "")),
            str(r.get("core_ic_role", "")),
            str(r.get("power_rails_and_strategy", "")),
            str(r.get("key_peripheral_bom_pattern", "")),
            str(r.get("sch_to_pcb_mapping", "")),
            str(r.get("rag_summary_zh", r.get("scheme_summary_zh", ""))),
            str(r.get("rag_summary_en", r.get("scheme_summary_en", ""))),
            " ".join(r.get("pcb_layout_rules", []) or []),
            " ".join(r.get("sch_drawing_rules", []) or []),
        ])
        toks = _tokenize(blob)
        docs.append((r, Counter(toks), len(toks), grade))

    if not docs:
        return []
    df: Counter = Counter()
    for _, tf, _, _ in docs:
        for k in tf:
            df[k] += 1
    avgdl = sum(dl for _, _, dl, _ in docs) / len(docs)
    n_docs = len(docs)
    q_toks = _tokenize(query)

    scored = []
    for rec, tf, dl, grade in docs:
        score = 0.0
        for qt in q_toks:
            f = tf.get(qt, 0)
            if f == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
            score += idf * (f * 2.2) / (f + 1.2 * (1.0 - 0.75 + 0.75 * dl / max(avgdl, 1.0)))
        if score > 0:
            score *= 0.85 + 0.05 * grade
            scored.append((score, rec))
    scored.sort(key=lambda x: -x[0])
    return [{"score": round(s, 3), **r} for s, r in scored[:top_k]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["submodule", "scheme"], required=True)
    ap.add_argument("--query", required=True)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--min-grade", type=float, default=3.8)
    args = ap.parse_args()
    hits = search_rag(args.kind, args.query, args.top_k, args.min_grade)
    for i, h in enumerate(hits, 1):
        print(f"#{i} [{h['id']}] score={h['score']} pcb={h.get('pcb_grade')} sch={h.get('sch_grade')} | {h.get('subcircuit_title')}")
        print(f"   ZH: {h.get('rag_summary_zh') or h.get('scheme_summary_zh', '')}")


if __name__ == "__main__":
    main()
