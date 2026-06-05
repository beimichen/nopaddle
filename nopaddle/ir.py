"""
Parsed-document intermediate representation (IR).

Small, dependency-free dataclasses describing a parsed document as a list of
pages, each holding typed regions (text, heading, table, formula, figure, ...)
with normalized bounding boxes. This is the single data contract every parser
backend produces and every consumer reads.

Coordinates are normalized to a 0-1000 integer scale so they are resolution-
and DPI-independent.
"""

import json
import logging
from dataclasses import asdict, dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class BBox:
    """Normalized bounding box on a 0-1000 integer scale."""
    x_min: int
    y_min: int
    x_max: int
    y_max: int

    def __post_init__(self):
        """Repair inverted or out-of-range coordinates."""
        if self.x_min > self.x_max:
            self.x_min, self.x_max = self.x_max, self.x_min
        if self.y_min > self.y_max:
            self.y_min, self.y_max = self.y_max, self.y_min
        self.x_min = max(0, min(self.x_min, 1000))
        self.y_min = max(0, min(self.y_min, 1000))
        self.x_max = max(0, min(self.x_max, 1000))
        self.y_max = max(0, min(self.y_max, 1000))

    def to_dict(self) -> dict[str, int]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, int]) -> "BBox":
        return cls(**data)


@dataclass
class Region:
    """A single typed document region (text, heading, table, formula, ...)."""
    element_type: str  # text, section_header, formula, table, figure, caption, ...
    content: str
    bbox: BBox
    page: int
    confidence: float = 1.0
    metadata: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        result = {
            "type": self.element_type,
            "content": self.content,
            "bbox": self.bbox.to_dict(),
            "page": self.page,
            "confidence": self.confidence,
        }
        if self.metadata:
            result["metadata"] = self.metadata
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Region":
        # Accept both 'type' and 'element_type' on input.
        element_type = data.get("type") or data.get("element_type", "text")
        bbox_data = data.get("bbox")
        bbox = BBox.from_dict(bbox_data) if bbox_data else BBox(0, 0, 1000, 1000)
        metadata = data.get("metadata") or None
        return cls(
            element_type=element_type,
            content=data.get("content", ""),
            bbox=bbox,
            page=data.get("page", 0),
            confidence=data.get("confidence", 1.0),
            metadata=metadata,
        )


@dataclass
class Page:
    """A single page and its regions, in reading order."""
    page_number: int
    width: int = 1000   # rendered pixel width (for de-normalizing bboxes)
    height: int = 1000  # rendered pixel height
    regions: list[Region] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_number": self.page_number,
            "width": self.width,
            "height": self.height,
            "regions": [r.to_dict() for r in self.regions],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Page":
        width = data.get("width") or 1000
        height = data.get("height") or 1000
        # Accept both 'regions' (current) and 'elements' (legacy) keys.
        raw = data.get("regions")
        if raw is None:
            raw = data.get("elements", [])
        return cls(
            page_number=data["page_number"],
            width=width,
            height=height,
            regions=[Region.from_dict(r) for r in raw],
        )


@dataclass
class ParsedDocument:
    """A complete parsed document: ordered pages plus document-level metadata."""
    pages: list[Page]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pages": [p.to_dict() for p in self.pages],
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ParsedDocument":
        return cls(
            pages=[Page.from_dict(p) for p in data.get("pages", [])],
            metadata=data.get("metadata", {}),
        )

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_json(cls, json_str: str) -> "ParsedDocument":
        return cls.from_dict(json.loads(json_str))

    def to_markdown(self) -> str:
        """Render the document as plain Markdown (headings, tables, formulas, prose)."""
        from .render import document_to_markdown  # lazy: keep ir.py dependency-free
        return document_to_markdown(self)
