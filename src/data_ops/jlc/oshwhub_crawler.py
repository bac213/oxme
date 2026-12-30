import csv
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
TARGET_COUNT = 120          # 目标宽松协议样本数（不含纯画板等低级项目）
MIN_GRADE = 3               # 最低推荐等级（想更严格可改为 4）
MAX_PAGES = 60              # 每页 40 个，60 页 = 最多扫描 2400 个
WORKERS = 3                 # 温和并发，避免触发限流
REQUEST_DELAY = 0.25        # 每个详情请求间隔（秒）
CHECKPOINT = "oshw_checkpoint.jsonl"
OUT_JSON = "oshw_permissive_100plus.json"
OUT_CSV = "oshw_permissive_100plus.csv"

EXCLUDE_KEYWORDS = [
    "NC", "ND", "SA", "GPL", "AGPL", "LGPL",
    "NON-COMMERCIAL", "NO-DERIV", "SHARE-ALIKE",
    "PROPRIETARY", "私有", "非商用", "禁止",
    "OPENATOM OHL",
]
ALLOW_KEYWORDS = [
    "MIT", "APACHE", "BSD", "CC0", "CC BY", "CC-BY",
    "PUBLIC DOMAIN", "UNLICENSE", "CERN-OHL-P", "CERN OHL-P",
    "ISC", "WTFPL", "ZLIB",
]


def is_permissive(lic: str) -> bool:
    if not lic:
        return False
    u = lic.strip().upper()
    if any(bad in u for bad in EXCLUDE_KEYWORDS):
        return False
    return any(ok in u for ok in ALLOW_KEYWORDS)


def get_json(url: str, timeout: int = 15) -> dict:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": UA,
            "Referer": "https://oshwhub.com/explore",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", errors="replace"))


def load_checkpoint() -> dict:
    seen = {}
    if os.path.exists(CHECKPOINT):
        with open(CHECKPOINT, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                seen[obj["uuid"]] = obj
    return seen


def fetch_detail(it: dict) -> dict | None:
    uid = it["uuid"]
    time.sleep(REQUEST_DELAY)
    for attempt in range(2):
        try:
            d = get_json(f"https://oshwhub.com/api/project/{uid}")
            res = d.get("result") or {}
            lic = (res.get("license") or "").strip()
            count = res.get("count") or it.get("count") or {}
            path = res.get("path") or it.get("path") or ""
            return {
                "uuid": uid,
                "name": res.get("name") or it.get("name") or "",
                "owner": (res.get("owner") or it.get("owner") or {}).get("nickname", ""),
                "license": lic,
                "permissive": is_permissive(lic),
                "origin": res.get("origin") or it.get("origin") or "",
                "grade": res.get("grade") if res.get("grade") is not None else it.get("grade"),
                "star": count.get("star", 0),
                "like": count.get("like", 0),
                "views": count.get("views", 0),
                "attachments_count": len(res.get("attachments") or []),
                "updated_at": res.get("updated_at") or it.get("updated_at") or "",
                "url": f"https://oshwhub.com/{path}",
                "intro": (res.get("introduction") or it.get("introduction") or "").replace("\n", " ").strip()[:240],
            }
        except Exception:
            if attempt == 0:
                time.sleep(1.0)
    return None


def export_results(seen: dict):
    perm = [
        r for r in seen.values()
        if r.get("permissive") and (r.get("grade") or 0) >= MIN_GRADE
    ]
    perm.sort(key=lambda x: (x.get("star", 0), x.get("views", 0)), reverse=True)

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(perm, f, ensure_ascii=False, indent=2)

    cols = [
        "name", "license", "grade", "star", "like", "views",
        "attachments_count", "owner", "updated_at", "url", "uuid", "intro",
    ]
    with open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(perm)
    return perm


def main():
    seen = load_checkpoint()
    perm_now = [r for r in seen.values() if r.get("permissive") and (r.get("grade") or 0) >= MIN_GRADE]
    print(f"已加载历史记录 {len(seen)} 条，其中符合条件的宽松协议项目 {len(perm_now)} 个")

    with open(CHECKPOINT, "a", encoding="utf-8") as ckpt:
        for page in range(1, MAX_PAGES + 1):
            if len(perm_now) >= TARGET_COUNT:
                break
            url = f"https://oshwhub.com/api/project?page={page}&pageSize=40&type=recommend&origin=pro"
            try:
                data = get_json(url)
                items = (data.get("result") or {}).get("lists") or []
            except Exception as e:
                print(f"[第 {page} 页列表失败] {e}")
                time.sleep(1.5)
                continue

            if not items:
                print(f"第 {page} 页无更多数据，提前结束。")
                break

            todo = [it for it in items if it.get("uuid") and it["uuid"] not in seen]
            print(f"第 {page} 页: 返回 {len(items)} 条，待核验 {len(todo)} 条")

            with ThreadPoolExecutor(max_workers=WORKERS) as ex:
                futs = [ex.submit(fetch_detail, it) for it in todo]
                for fut in as_completed(futs):
                    row = fut.result()
                    if not row:
                        continue
                    seen[row["uuid"]] = row
                    ckpt.write(json.dumps(row, ensure_ascii=False) + "\n")
                    ckpt.flush()
                    if row["permissive"] and (row.get("grade") or 0) >= MIN_GRADE:
                        perm_now.append(row)
                        print(f"  + [{len(perm_now)}/{TARGET_COUNT}] [{row['license']}] {row['name']} (star={row['star']}, g={row['grade']})")

    perm = export_results(seen)
    print(f"\n完成！共扫描 {len(seen)} 个项目，导出宽松协议高质量样本 {len(perm)} 个 -> {OUT_JSON} / {OUT_CSV}")


if __name__ == "__main__":
    main()