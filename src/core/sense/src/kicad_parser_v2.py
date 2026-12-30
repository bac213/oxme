"""v2 KiCad PCB parser wrapper applying Fix 1 (`classify_net_v2`).

Reuses v1 S-expression geometry & pad parsing from `src/kicad_parser.py` without modifying it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from .kicad_parser import parse_kicad_pcb, parse_kicad_pcb_text
from .schema import BoardIR
from .schema_v2 import classify_net_v2


def _upgrade_board_nets_v2(board: BoardIR) -> BoardIR:
    for ni in board.nets.values():
        ni.is_power, ni.is_gnd = classify_net_v2(ni.name)
    return board


def parse_kicad_pcb_text_v2(
    text: str,
    board_id: str = "board",
    source_path: str = "<memory>",
) -> BoardIR:
    board = parse_kicad_pcb_text(text, board_id=board_id, source_path=source_path)
    return _upgrade_board_nets_v2(board)


def parse_kicad_pcb_v2(path: str | Path, board_id: Optional[str] = None) -> BoardIR:
    board = parse_kicad_pcb(path, board_id=board_id)
    return _upgrade_board_nets_v2(board)
