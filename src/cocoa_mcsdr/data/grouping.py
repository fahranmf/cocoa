"""Heuristic anti-leakage grouping derived from file names and capture timestamps."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

_NYARKO_RE = re.compile(r"^nyarko_(.+?)_jpg\.rf\.", re.IGNORECASE)
_COCOA3_RE = re.compile(r"^cocoa3_(.+?)_jpg\.rf\.", re.IGNORECASE)

_BRYAN_IMG_RE = re.compile(r"^bryan_IMG_(\d{8})_(\d{6})")
_BRYAN_IMAGE_RE = re.compile(r"^bryan_Image (\d{4}-\d{2}-\d{2}) (\d{1,2})\.(\d{2})\.(\d{2})")
_MONILIA_RE = re.compile(r"^monilia_m3_IMG_(\d{8})_(\d{6})")


def parse_timestamp_info(filename: str) -> tuple[datetime, str] | None:
    """Return (timestamp, series) for recognised timestamped filenames."""
    stem = Path(filename).stem
    match = _BRYAN_IMG_RE.match(stem)
    if match:
        return datetime.strptime(match.group(1) + match.group(2), "%Y%m%d%H%M%S"), "bryan_IMG"
    match = _BRYAN_IMAGE_RE.match(stem)
    if match:
        stamp = f"{match.group(1)} {int(match.group(2)):02d}:{match.group(3)}:{match.group(4)}"
        return datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S"), "bryan_Image"
    match = _MONILIA_RE.match(stem)
    if match:
        return datetime.strptime(match.group(1) + match.group(2), "%Y%m%d%H%M%S"), "monilia_m3_IMG"
    return None


def parse_timestamp(filename: str) -> datetime | None:
    info = parse_timestamp_info(filename)
    return info[0] if info else None


def _static_group_id(source: str, filename: str) -> str | None:
    stem = Path(filename).stem
    if source == "nyarko":
        match = _NYARKO_RE.match(stem)
        if match:
            return f"nyarko:{match.group(1)}"
    if source == "cocoa3":
        match = _COCOA3_RE.match(stem)
        if match:
            return f"cocoa3:{match.group(1)}"
    if source == "serrano":
        match = re.match(r"^serrano_(.+)_\d+$", stem)
        if match:
            return f"serrano:{match.group(1)}"
    if source == "ID":
        match = re.match(r"^ID_(.+)_\d+$", stem)
        if match:
            return f"ID:{match.group(1)}"
    return None


def assign_group_ids(frame: pd.DataFrame, session_gap_minutes: float = 10.0) -> pd.DataFrame:
    """Assign deterministic group IDs to every clean-manifest row."""
    result = frame.copy().reset_index(drop=True)
    result["group_id"] = ""

    pending_sessions: dict[tuple[str, str, str], list[tuple[datetime, int, str]]] = defaultdict(list)
    used_ids: set[str] = set()

    for index, row in result.iterrows():
        filename = Path(str(row["rel_path"])).name
        source = str(row["source"])
        timestamp_info = parse_timestamp_info(filename)
        if timestamp_info is not None:
            timestamp, series = timestamp_info
            key = (source, series, timestamp.strftime("%Y%m%d"))
            pending_sessions[key].append((timestamp, int(index), str(row["rel_path"])))
            continue
        group_id = _static_group_id(source, filename)
        if group_id is None:
            group_id = f"{source}:{Path(filename).stem}"
        result.at[index, "group_id"] = group_id
        used_ids.add(group_id)

    gap_seconds = float(session_gap_minutes) * 60.0
    for (source, series, _day), items in sorted(pending_sessions.items()):
        items.sort(key=lambda item: (item[0], item[2]))
        session_rows: list[tuple[datetime, int, str]] = []
        session_start: datetime | None = None
        previous: datetime | None = None

        def flush(rows: list[tuple[datetime, int, str]], start: datetime) -> None:
            base_id = f"{source}:{series}:{start:%Y%m%dT%H%M%S}"
            group_id = base_id
            suffix = 1
            while group_id in used_ids:
                suffix += 1
                group_id = f"{base_id}-{suffix}"
            used_ids.add(group_id)
            for _, row_index, _ in rows:
                result.at[row_index, "group_id"] = group_id

        for timestamp, row_index, rel_path in items:
            if previous is not None and (timestamp - previous).total_seconds() > gap_seconds:
                assert session_start is not None
                flush(session_rows, session_start)
                session_rows = []
                session_start = None
            if session_start is None:
                session_start = timestamp
            session_rows.append((timestamp, row_index, rel_path))
            previous = timestamp
        if session_rows and session_start is not None:
            flush(session_rows, session_start)

    return result


def summarize_groups(frame: pd.DataFrame) -> dict[str, Any]:
    if frame.empty:
        return {
            "group_count": 0,
            "singleton_groups": 0,
            "largest_group_size": 0,
            "multi_class_group_count": 0,
            "group_size_distribution": {},
            "groups_per_source": {},
            "multi_class_groups": [],
        }
    grouped = frame.groupby("group_id")
    sizes = grouped.size()
    multi_class = grouped["class_name"].nunique()
    multi_class_ids = sorted(multi_class[multi_class > 1].index.tolist())
    top_groups = (
        frame.groupby("group_id")
        .agg(size=("sample_id", "size"), classes=("class_name", lambda values: ",".join(sorted(set(values)))))
        .sort_values(by=["size", "classes"], ascending=[False, True])
        .head(20)
    )
    source_counts = frame.assign(_source_prefix=frame["group_id"].str.split(":").str[0])
    per_source = source_counts.groupby("_source_prefix")["group_id"].nunique().sort_index()
    return {
        "group_count": int(len(sizes)),
        "singleton_groups": int((sizes == 1).sum()),
        "largest_group_size": int(sizes.max()) if len(sizes) else 0,
        "multi_class_group_count": int(len(multi_class_ids)),
        "multi_class_groups": multi_class_ids,
        "group_size_distribution": {str(k): int(v) for k, v in Counter(sizes.tolist()).items()},
        "groups_per_source": {str(k): int(v) for k, v in per_source.items()},
        "top_groups": [
            {"group_id": str(group_id), "size": int(row["size"]), "classes": str(row["classes"])}
            for group_id, row in top_groups.iterrows()
        ],
    }
