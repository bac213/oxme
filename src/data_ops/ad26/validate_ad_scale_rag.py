# -*- coding: utf-8 -*-
r"""Validator for ad_scale/rag shards (reuses pcb-rag-judge-lab validate_rag_output.py verbatim)."""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB = Path(r'E:\rwkk\tools\pcb-rag-judge-lab')
sys.path.insert(0, str(LAB / 'src'))
import validate_rag_output as V  # noqa: E402

V.RAG_LAB = HERE / 'rag'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard', required=True)
    ap.add_argument('--wave', type=int, default=2)
    args = ap.parse_args()
    sys.exit(V.validate_shard(args.shard, wave=args.wave))


if __name__ == '__main__':
    raise SystemExit(main())
