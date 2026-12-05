"""Generate canonical terrain deterministically from specification and seed."""
import random

from src.api import GenerationFailure, Terrain, TerrainGenerationSpec, TerrainTopology

_NEIGHBORS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _fail(reason):
    failure = GenerationFailure("TerrainGenerator", reason)
    if isinstance(failure, BaseException):
        raise failure
    raise ValueError(f"TerrainGenerator: {reason}")


class TerrainGenerator:
    """Keep state local; identical inputs must also agree across fresh instances."""

    def __init__(self) -> None:
        pass  # no state is kept between calls

    def generate_terrain(self, specification: TerrainGenerationSpec, seed: int) -> Terrain:
        rng = random.Random(seed)  # local generator: same inputs give the same terrain
        builders = {
            TerrainTopology.STRAIGHT_PATH: self._straight,
            TerrainTopology.BENT_PATH: self._bent,
            TerrainTopology.BRANCHING_TREE: self._tree,
            TerrainTopology.GENERAL: self._general,
        }
        build = builders[specification.topology]
        for _ in range(specification.max_attempts):
            cells = build(specification, rng)
            if cells is not None:
                return Terrain(tuple(
                    "".join("." if (r, c) in cells else "#" for c in range(specification.columns))
                    for r in range(specification.rows)
                ))
        _fail(f"no {specification.topology.name} terrain found within "
              f"{specification.max_attempts} attempts")

    # ----- topology builders: each returns a set of (row, column) floor cells or None -----

    def _straight(self, spec, rng):
        lo = max(spec.min_open_tiles, 2)
        hi = min(spec.max_open_tiles, max(spec.rows, spec.columns))
        if lo > hi:
            return None
        n = rng.randint(lo, hi)
        orientations = []
        if n <= spec.columns:
            orientations.append("horizontal")
        if n <= spec.rows:
            orientations.append("vertical")
        if rng.choice(orientations) == "horizontal":
            row = rng.randrange(spec.rows)
            col0 = rng.randrange(spec.columns - n + 1)
            return {(row, col0 + i) for i in range(n)}
        col = rng.randrange(spec.columns)
        row0 = rng.randrange(spec.rows - n + 1)
        return {(row0 + i, col) for i in range(n)}

    def _bent(self, spec, rng):
        """One corner with a horizontal arm and a vertical arm, each at least one cell."""
        lo = max(spec.min_open_tiles, 3)
        hi = min(spec.max_open_tiles, spec.rows + spec.columns - 1)
        if lo > hi or spec.rows < 2 or spec.columns < 2:
            return None
        n = rng.randint(lo, hi)
        a_min = max(1, n - 1 - (spec.rows - 1))
        a_max = min(spec.columns - 1, n - 2)
        if a_min > a_max:
            return None
        a = rng.randint(a_min, a_max)  # horizontal arm length (excluding the corner)
        b = n - 1 - a                  # vertical arm length (excluding the corner)
        step_c = rng.choice((-1, 1))
        step_r = rng.choice((-1, 1))
        corner_cols = [c for c in range(spec.columns) if 0 <= c + step_c * a < spec.columns]
        corner_rows = [r for r in range(spec.rows) if 0 <= r + step_r * b < spec.rows]
        corner_r = rng.choice(corner_rows)
        corner_c = rng.choice(corner_cols)
        return (
            {(corner_r, corner_c + step_c * i) for i in range(a + 1)}
            | {(corner_r + step_r * i, corner_c) for i in range(b + 1)}
        )

    def _tree(self, spec, rng):
        """Acyclic connected floor that contains a junction (a tile with 3+ floor neighbors)."""
        lo = max(spec.min_open_tiles, 4)
        hi = min(spec.max_open_tiles, spec.rows * spec.columns)
        if lo > hi:
            return None
        n = rng.randint(lo, hi)
        centers = [
            (r, c) for r in range(spec.rows) for c in range(spec.columns)
            if len(self._inside(spec, (r, c))) >= 3
        ]
        if not centers:
            return None
        center = rng.choice(centers)
        around = self._inside(spec, center)
        rng.shuffle(around)
        arms = rng.randint(3, min(len(around), n - 1))
        cells = {center, *around[:arms]}
        while len(cells) < n:
            # A new tile may touch exactly one existing tile, so no cycle can form.
            frontier = sorted({
                nb for cell in cells for nb in self._inside(spec, cell)
                if nb not in cells
                and sum(1 for x in self._inside(spec, nb) if x in cells) == 1
            })
            if not frontier:
                return None
            cells.add(rng.choice(frontier))
        return cells

    def _general(self, spec, rng):
        """Any connected floor shape."""
        lo = max(spec.min_open_tiles, 1)
        hi = min(spec.max_open_tiles, spec.rows * spec.columns)
        if lo > hi:
            return None
        n = rng.randint(lo, hi)
        cells = {(rng.randrange(spec.rows), rng.randrange(spec.columns))}
        while len(cells) < n:
            frontier = sorted({
                nb for cell in cells for nb in self._inside(spec, cell) if nb not in cells
            })
            if not frontier:
                return None
            cells.add(rng.choice(frontier))
        return cells

    @staticmethod
    def _inside(spec, cell):
        return [
            (cell[0] + dr, cell[1] + dc) for dr, dc in _NEIGHBORS
            if 0 <= cell[0] + dr < spec.rows and 0 <= cell[1] + dc < spec.columns
        ]
