from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class SectionLine:
    id: str
    name: str
    points_m: np.ndarray

    @property
    def num_points(self) -> int:
        return int(self.points_m.shape[0])


def _iter_section_lines(xml_path: Path) -> Iterator[SectionLine]:
    context = ET.iterparse(str(xml_path), events=("end",))
    for _, elem in context:
        if elem.tag != "section_line":
            continue
        sid = elem.attrib.get("id", "").strip()
        name = elem.attrib.get("name", "").strip()
        rows: List[List[float]] = []
        for pt in elem.findall("pt"):
            try:
                x = float(pt.findtext("x", "").strip())
                y = float(pt.findtext("y", "").strip())
                z = float(pt.findtext("z", "").strip())
            except (TypeError, ValueError):
                log.warning("Skipping malformed <pt> in section_line %s", sid)
                continue
            rows.append([x, y, z])
        elem.clear()
        if not sid:
            log.warning("Skipping section_line with empty id")
            continue
        if len(rows) < 2:
            log.warning("Section line %s has fewer than 2 points; skipping", sid)
            continue
        yield SectionLine(id=sid, name=name, points_m=np.asarray(rows, dtype=np.float64))


def load_section_lines(xml_path: str | Path) -> Dict[str, SectionLine]:
    xml_path = Path(xml_path)
    if not xml_path.exists():
        raise FileNotFoundError(f"XML not found: {xml_path}")

    lines: Dict[str, SectionLine] = {}
    for line in _iter_section_lines(xml_path):
        if line.id in lines:
            log.warning("Duplicate section_line id %s; keeping the latest", line.id)
        lines[line.id] = line
    log.info("Loaded %d section lines from %s", len(lines), xml_path)
    return lines


def resolve_section_ids(
    all_lines: Dict[str, SectionLine],
    *,
    section_line_id: str | None = None,
    section_line_ids: List[str] | None = None,
    section_line_name: str | None = None,
    process_all: bool = False,
) -> List[str]:
    if process_all:
        return list(all_lines.keys())

    selectors: List[str] = []
    if section_line_id:
        selectors.append(section_line_id)
    if section_line_ids:
        selectors.extend(section_line_ids)
    if section_line_name:
        selectors.append(section_line_name)
    if not selectors:
        raise ValueError(
            "No section line specified. Pass --section-line-id, "
            "--section-line-ids, --section-line-name, or --all."
        )

    by_name = {ln.name: ln.id for ln in all_lines.values() if ln.name}
    resolved: List[str] = []
    missing: List[str] = []
    for raw in selectors:
        s = raw.strip()
        if s in all_lines:
            resolved.append(s)
        elif s in by_name:
            resolved.append(by_name[s])
        else:
            missing.append(s)
    if missing:
        raise KeyError(
            f"Section line(s) not found in XML: {missing}. "
            f"Available count: {len(all_lines)}."
        )
    seen = set()
    ordered: List[str] = []
    for sid in resolved:
        if sid not in seen:
            ordered.append(sid)
            seen.add(sid)
    return ordered
