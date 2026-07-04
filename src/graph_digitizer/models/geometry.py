"""Primitive geometric types shared by all pipeline artifacts."""

from __future__ import annotations

from pydantic import BaseModel, model_validator


class BBox(BaseModel):
    """Axis-aligned bounding box in image pixel coordinates (x0,y0 top-left inclusive)."""

    x0: int
    y0: int
    x1: int
    y1: int

    @model_validator(mode="after")
    def _ordered(self) -> BBox:
        if self.x1 <= self.x0 or self.y1 <= self.y0:
            raise ValueError(f"degenerate bbox: ({self.x0},{self.y0})-({self.x1},{self.y1})")
        return self

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    def clamp(self, img_w: int, img_h: int) -> BBox:
        return BBox(
            x0=max(0, min(self.x0, img_w - 1)),
            y0=max(0, min(self.y0, img_h - 1)),
            x1=max(1, min(self.x1, img_w)),
            y1=max(1, min(self.y1, img_h)),
        )


class PixelPoint(BaseModel):
    """A point in pixel coordinates of a specific (panel) image."""

    x: float
    y: float
