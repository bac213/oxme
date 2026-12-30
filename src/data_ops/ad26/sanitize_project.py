# -*- coding: utf-8 -*-
r"""清洗 .PrjPcb：去掉指向不存在文件的文档段与模板行，让 AD 能把工程打开。

AD 的 DM_OpenProject 在工程引用缺失时会直接返回 Nil（脚本里没有弹窗可点），
而 GitHub 上的工程常引用仓库里根本没提交的生成产物（Gerber / 报告 / OutJob 输出）
或作者本机的模板路径。这里不改原始文件，另写一份同目录的 <stem>__sanitized.PrjPcb：

* [DocumentN] / [GeneratedDocumentN] 段：DocumentPath 指向的文件不存在 -> 整段删除；
* Template= 行：指向的模板不存在 -> 删除该行；
* 其余字节原样保留（utf-8 + surrogateescape 往返，不改换行、不改编码）。

用法：
    python sanitize_project.py <in.PrjPcb> <out.PrjPcb>
"""
import json
import re
import sys
from pathlib import Path

DOC_RE = re.compile(r'^DocumentPath=(.*)$')
TPL_RE = re.compile(r'^Template=(.*)$')
SEC_RE = re.compile(r'^\[(Document|GeneratedDocument)(\d+)\]$')


def _bare(line):
    return line.rstrip('\r')


def sanitize(prj, out):
    """返回 dict(dropped_docs=[...], dropped_template=bool, kept_docs=int)。"""
    prj = Path(prj)
    raw = prj.read_bytes().decode('utf-8', errors='surrogateescape')
    lines = raw.split('\n')
    base = prj.parent
    out_lines = []
    dropped_docs = []
    dropped_tpl = False
    kept = 0
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        head = _bare(line)
        if head.startswith('[') and head.endswith(']'):
            j = i + 1
            while j < n and not (_bare(lines[j]).startswith('[') and _bare(lines[j]).endswith(']')):
                j += 1
            block = lines[i:j]
            if SEC_RE.match(head):
                dp = None
                for bl in block:
                    m = DOC_RE.match(_bare(bl))
                    if m:
                        dp = m.group(1).strip()
                        break
                if dp is not None:
                    p = Path(dp) if Path(dp).is_absolute() else (base / dp)
                    if not p.exists():
                        dropped_docs.append(dp)
                        i = j
                        continue
                    kept += 1
            out_lines.extend(block)
            i = j
            continue
        m = TPL_RE.match(head)
        if m:
            tpl = m.group(1).strip()
            if tpl and not Path(tpl).exists():
                dropped_tpl = True
                i += 1
                continue
        out_lines.append(line)
        i += 1
    Path(out).write_bytes('\n'.join(out_lines).encode('utf-8', errors='surrogateescape'))
    return dict(dropped_docs=dropped_docs, dropped_template=dropped_tpl, kept_docs=kept)


def main():
    if len(sys.argv) < 3:
        print('usage: sanitize_project.py <in.PrjPcb> <out.PrjPcb>')
        return 1
    rep = sanitize(sys.argv[1], sys.argv[2])
    print(json.dumps(rep, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
