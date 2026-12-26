"""Data-provenance registry.

Every table the platform serves is tagged with where it came from, when it was
retrieved, under what licence, and -- critically -- whether it is **measured**
(streamed from an external source), **modelled** (produced by a simulation the
engine owns), or **derived** (computed from other columns).

That distinction is the difference between an honest system and one that quietly
passes simulation output off as instrumentation. The dashboard renders this
registry directly; the audit reports embed it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

import pandas as pd

ORIGIN_MEASURED = "measured"
ORIGIN_MODELLED = "modelled"
ORIGIN_DERIVED = "derived"

ORIGIN_COLORS: Dict[str, str] = {
    ORIGIN_MEASURED: "#2E7D32",
    ORIGIN_MODELLED: "#E8A33D",
    ORIGIN_DERIVED: "#5C6BC0",
}


@dataclass
class Provenance:
    """Where one dataset came from and how much of it is real."""

    dataset: str
    origin: str
    source_name: str
    source_url: str = ""
    licence: str = ""
    retrieved_at: str = ""
    rows: int = 0
    coverage: str = ""
    resolution: str = ""
    notes: str = ""
    citations: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.origin not in ORIGIN_COLORS:
            raise ValueError(
                f"origin must be one of {sorted(ORIGIN_COLORS)}, got {self.origin!r}"
            )
        if not self.retrieved_at:
            self.retrieved_at = datetime.now().isoformat(timespec="seconds")

    @property
    def is_measured(self) -> bool:
        return self.origin == ORIGIN_MEASURED

    def to_row(self) -> Dict[str, object]:
        return {
            "Dataset": self.dataset,
            "Origin": self.origin,
            "Source": self.source_name,
            "Licence": self.licence or "n/a",
            "Rows": self.rows,
            "Coverage": self.coverage,
            "Resolution": self.resolution,
            "Retrieved": self.retrieved_at,
            "URL": self.source_url,
        }


class ProvenanceRegistry:
    """Ordered collection of provenance records."""

    def __init__(self) -> None:
        self._records: Dict[str, Provenance] = {}

    def register(self, record: Provenance) -> Provenance:
        self._records[record.dataset] = record
        return record

    def update_rows(self, dataset: str, rows: int) -> None:
        if dataset in self._records:
            self._records[dataset].rows = rows

    def get(self, dataset: str) -> Optional[Provenance]:
        return self._records.get(dataset)

    def all(self) -> List[Provenance]:
        return list(self._records.values())

    def measured_share(self) -> float:
        """Fraction of registered datasets that are externally measured."""
        records = self.all()
        if not records:
            return 0.0
        return sum(1 for record in records if record.is_measured) / len(records)

    def as_frame(self) -> pd.DataFrame:
        """Tabular view for the dashboard and reports."""
        if not self._records:
            return pd.DataFrame(
                columns=["Dataset", "Origin", "Source", "Licence", "Rows",
                         "Coverage", "Resolution", "Retrieved", "URL"]
            )
        return pd.DataFrame([record.to_row() for record in self.all()])

    def to_markdown(self) -> str:
        """Markdown table for README/report embedding."""
        lines = [
            "| Dataset | Origin | Source | Licence | Rows | Resolution | Retrieved |",
            "|---|---|---|---|---|---|---|",
        ]
        for record in self.all():
            lines.append(
                f"| `{record.dataset}` | {record.origin} | {record.source_name} | "
                f"{record.licence or 'n/a'} | {record.rows:,} | {record.resolution} | {record.retrieved_at} |"
            )
        return "\n".join(lines)


__all__ = [
    "Provenance",
    "ProvenanceRegistry",
    "ORIGIN_MEASURED",
    "ORIGIN_MODELLED",
    "ORIGIN_DERIVED",
    "ORIGIN_COLORS",
]
