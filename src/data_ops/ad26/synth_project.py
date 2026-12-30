# -*- coding: utf-8 -*-
r"""合成一个"现代格式"的 .PrjPcb：借用 donor 工程的外壳，只保留指定的文档。

用途：验证 AD 打不开新克隆工程是不是因为工程文件格式太老（旧版 AD / 其他工具写的）。

用法：
    python synth_project.py <donor.PrjPcb> <out.PrjPcb> <doc1> [<doc2> ...]
文档路径写相对 out 所在目录的相对路径（或绝对路径）。
"""
import re
import sys
from pathlib import Path

DROP_RE = re.compile(r'^\[(Document\d+|GeneratedDocument\d+|Parameter\d+|ProjectVariant\d+|'
                     r'OutputGroup\d+|Generic_.*|SmartPDF)\]$')

DOC_TEMPLATE = """[Document{n}]
DocumentPath={path}
AnnotationEnabled=1
AnnotateStartValue=1
AnnotationIndexControlEnabled=0
AnnotateSuffix=
AnnotateScope=All
AnnotateOrder=-1
DoLibraryUpdate=1
DoDatabaseUpdate=1
ClassGenCCAutoEnabled=1
ClassGenCCAutoRoomEnabled=1
ClassGenNCAutoScope=None
DItemRevisionGUID=
GenerateClassCluster=0
DocumentUniqueId=
"""


def synth(donor, out, docs):
    raw = Path(donor).read_bytes().decode('utf-8', errors='surrogateescape')
    if raw.startswith('\ufeff'):
        raw = raw[1:]
    lines = raw.split('\n')
    kept = []
    i = 0
    n = len(lines)
    while i < n:
        s = lines[i].rstrip('\r')
        if s.startswith('[') and s.endswith(']'):
            j = i + 1
            while j < n and not (lines[j].rstrip('\r').startswith('[')
                                 and lines[j].rstrip('\r').endswith(']')):
                j += 1
            if not DROP_RE.match(s):
                kept.extend(l.rstrip('\r') for l in lines[i:j])
            i = j
            continue
        i += 1
    blocks = []
    for k, d in enumerate(docs, 1):
        blocks.append(DOC_TEMPLATE.format(n=k, path=d))
    text = '\r\n'.join(kept) + '\r\n' + '\r\n'.join(b.strip('\n') for b in blocks) + '\r\n'
    Path(out).write_bytes(b'\xef\xbb\xbf' + text.encode('utf-8', errors='surrogateescape'))
    return dict(kept_sections=len([1 for l in kept if l.startswith('[')]), docs=len(docs))


def main():
    if len(sys.argv) < 4:
        print('usage: synth_project.py <donor.PrjPcb> <out.PrjPcb> <doc> [doc...]')
        return 1
    rep = synth(sys.argv[1], sys.argv[2], sys.argv[3:])
    print(rep)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
