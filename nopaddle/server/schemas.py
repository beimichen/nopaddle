"""
Pydantic request/response models for the FastAPI service.

These mirror the dependency-free dataclasses in :mod:`nopaddle.ir` exactly as
they are serialized by their ``to_dict()`` methods — they exist purely to give
the HTTP layer a typed, self-documenting schema (and OpenAPI docs). The parser
core never imports these; conversion is one-way (IR ``to_dict()`` -> model).

Note the field aliases: :meth:`nopaddle.ir.Region.to_dict` emits the key
``"type"`` (not ``"element_type"``), so :class:`RegionModel` aliases it. Pydantic
v2 is assumed (FastAPI >= 0.110 pulls it in via the ``serve`` extra).
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class BBoxModel(BaseModel):
    """Normalized bounding box on a 0-1000 integer scale (mirrors ``ir.BBox``)."""

    x_min: int
    y_min: int
    x_max: int
    y_max: int


class RegionModel(BaseModel):
    """A single typed document region (mirrors ``ir.Region.to_dict()``).

    ``ir.Region.to_dict()`` serializes ``element_type`` under the key ``"type"``
    and omits ``metadata`` when it is empty, so this model aliases the field and
    makes ``metadata`` optional. ``populate_by_name`` lets it accept either the
    wire key (``type``) or the Python name (``element_type``).
    """

    model_config = ConfigDict(populate_by_name=True)

    element_type: str = Field(alias="type")
    content: str
    bbox: BBoxModel
    page: int
    confidence: float = 1.0
    metadata: dict[str, Any] | None = None


class PageModel(BaseModel):
    """A single page and its regions (mirrors ``ir.Page.to_dict()``)."""

    page_number: int
    width: int = 1000
    height: int = 1000
    regions: list[RegionModel] = Field(default_factory=list)


class ParsedDocumentModel(BaseModel):
    """A complete parsed document (mirrors ``ir.ParsedDocument.to_dict()``)."""

    pages: list[PageModel] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ParseResponse(BaseModel):
    """Envelope returned by ``POST /parse`` in the default (JSON) mode.

    Carries the full parsed document plus a couple of convenience counters so
    clients can sanity-check a result without walking every page.
    """

    document: ParsedDocumentModel
    num_pages: int
    num_regions: int


class MarkdownResponse(BaseModel):
    """Envelope returned by ``POST /parse?format=markdown``."""

    markdown: str


class HealthResponse(BaseModel):
    """Body returned by ``GET /healthz``."""

    status: str = "ok"


__all__ = [
    "BBoxModel",
    "RegionModel",
    "PageModel",
    "ParsedDocumentModel",
    "ParseResponse",
    "MarkdownResponse",
    "HealthResponse",
]
