#!/usr/bin/env python3
"""Re-slice wave3_thin_03 (43) + wave3_thin_04 (43) into 5 mini-shards <= 18 pairs
so each Codex gpt-6.3-astra xhigh session fits comfortably within 272k context."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

ROOT = Path(r"e:\rwkk\tools\pcb-rag-judge-lab")
SHARDS_DIR = ROOT / "shards"
PROMPTS_DIR = SHARDS_DIR / "prompts"

TEMPLATE_PROMPT = (PROMPTS_DIR / "wave3_thin_03.md").read_text(encoding="utf-8")

SPEC = [
    ("wave3_thin_03a", "wave3_thin_03", 0, 18),
    ("wave3_thin_03b", "wave3_thin_03", 18, 36),
    ("wave3_thin_03c", "wave3_thin_03", 36, 43),  # plus first 10 from 04? No, let's pool 86 cleanly!
]


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main() -> None:
    pool: list[tuple[Path, dict]] = []
    for src_name in ("wave3_thin_03", "wave3_thin_04"):
        src_dir = SHARDS_DIR / src_name
        man = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
        for item in man["items"]:
            pool.append((src_dir, item))

    assert len(pool) == 86, f"Expected 86 items, got {len(pool)}"
    seen_ids = set()
    for _, item in pool:
        assert item["id"] not in seen_ids, f"Duplicate id: {item['id']}"
        seen_ids.add(item["id"])

    slices = [
        ("wave3_thin_03a", 0, 18),
        ("wave3_thin_03b", 18, 36),
        ("wave3_thin_03c", 36, 53),
        ("wave3_thin_04a", 53, 70),
        ("wave3_thin_04b", 70, 86),
    ]

    summary = []
    for name, start, end in slices:
        chunk = pool[start:end]
        dst_dir = SHARDS_DIR / name
        if dst_dir.exists():
            shutil.rmtree(dst_dir)
        dst_dir.mkdir(parents=True, exist_ok=True)

        items_out = []
        for src_dir, item in chunk:
            for key in ("pcb_image", "sch_image", "fact"):
                rel = item[key]
                src_file = src_dir / rel
                assert src_file.exists(), f"Missing {src_file}"
                link_or_copy(src_file, dst_dir / rel)
            items_out.append(item)

        manifest_out = {
            "shard": name,
            "count": len(items_out),
            "source": "resliced_from_wave3_thin_03_04_for_272k_ctx",
            "items": items_out,
        }
        (dst_dir / "manifest.json").write_text(
            json.dumps(manifest_out, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        # Build tailored prompt
        prompt = TEMPLATE_PROMPT.replace("wave3_thin_03", name)
        prompt = prompt.replace("（共 `43` 对同 IC 原理图 + PCB 联合样本）", f"（共 `{len(items_out)}` 对同 IC 原理图 + PCB 联合样本，已按 272k 上下文防压缩精切 `<= 18` 对）")
        prompt = prompt.replace("全部 `43` 对主分片", f"全部 `{len(items_out)}` 对主分片")
        prompt = prompt.replace("43/43 pairs", f"{len(items_out)}/{len(items_out)} pairs")
        prompt += "\n- **中性术语纪律**：所有输出 JSON 字段文本严禁提及第三方竞品 EDA 软件名（统一使用中性术语如「原理图/PCB/网表/子电路」）。\n"
        (PROMPTS_DIR / f"{name}.md").write_text(prompt, encoding="utf-8")

        summary.append((name, len(items_out)))
        print(f"CREATED {name}: {len(items_out)} pairs -> {dst_dir}")

    assert sum(c for _, c in summary) == 86
    print("ALL_5_MINI_SHARDS_READY | total=86")


if __name__ == "__main__":
    main()
