from collections.abc import Iterable

import cv2
import numpy as np
from numpy.typing import NDArray


class WaitingHeatmap:
    def __init__(self, width: int, height: int, cell_size: int = 24) -> None:
        self.width = width
        self.height = height
        self.cell_size = cell_size
        columns = (width + cell_size - 1) // cell_size
        rows = (height + cell_size - 1) // cell_size
        self.grid = np.zeros((rows, columns), dtype=np.float32)

    def add(
        self,
        positions: Iterable[tuple[float, float]],
        seconds: float,
    ) -> None:
        if seconds <= 0:
            return

        for x, y in positions:
            if 0 <= x < self.width and 0 <= y < self.height:
                column = int(x) // self.cell_size
                row = int(y) // self.cell_size
                self.grid[row, column] += seconds

    def render(self, reference_frame: NDArray) -> NDArray:
        if self.grid.max() == 0:
            return reference_frame.copy()

        density = cv2.GaussianBlur(self.grid, (5, 5), 0)
        density = cv2.resize(
            density, (self.width, self.height), interpolation=cv2.INTER_LINEAR
        )
        normalized = density / density.max()
        colors = cv2.applyColorMap(
            (normalized * 255).astype(np.uint8), cv2.COLORMAP_TURBO
        )
        alpha = normalized[:, :, None] * 0.65
        return (reference_frame * (1 - alpha) + colors * alpha).astype(np.uint8)
