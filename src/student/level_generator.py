"""Build a canonical level using the injected terrain generator."""
import random
from collections import deque

from src.api import (
    ArtifactDefinition, CharacterDefinition, EnemyDefinition, GenerationFailure,
    LevelDefinition, LevelSpecification, Position, TerrainGeneratorContract,
    TerrainTopology,
)

_NEIGHBORS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _fail(reason):
    failure = GenerationFailure("LevelGenerator", reason)
    if isinstance(failure, BaseException):
        raise failure
    raise ValueError(f"LevelGenerator: {reason}")


class LevelGenerator:
    """Use the supplied TerrainGeneratorContract; do not instantiate a replacement."""

    def __init__(self, terrain_generator: TerrainGeneratorContract) -> None:
        self._terrain_generator = terrain_generator

    def generate_level(self, specification: LevelSpecification, seed: int) -> LevelDefinition:
        rng = random.Random(seed)  # local generator: same inputs give the same level
        for attempt in range(specification.max_attempts):
            terrain_seed = seed if attempt == 0 else rng.randrange(2 ** 31)
            terrain = self._terrain_generator.generate_terrain(
                specification.terrain_spec, terrain_seed
            )
            level = self._assemble(specification, seed, terrain, rng)
            if level is not None:
                return level
        _fail(f"no acceptable level found within {specification.max_attempts} attempts")

    # ----- one attempt -----------------------------------------------------

    def _assemble(self, spec, seed, terrain, rng):
        floor = [
            (r, c) for r in range(terrain.rows) for c in range(terrain.columns)
            if terrain.is_traversable(Position(r, c))
        ]
        if len(floor) < 2:
            return None
        graph = self._graph(floor)
        if len(self._distances(graph, floor[0])) != len(floor):
            return None  # floor must be connected

        degrees = [len(graph[cell]) for cell in floor]
        if sum(1 for d in degrees if d >= 3) < spec.min_branch_tiles:
            return None
        if sum(1 for d in degrees if d == 1) > spec.max_dead_end_tiles:
            return None

        endpoints = self._choose_endpoints(spec, graph, floor, rng)
        if endpoints is None:
            return None
        start, exit_cell = endpoints

        reserved = set() if spec.allow_entities_on_endpoints else {start, exit_cell}
        pool = [cell for cell in floor if cell not in reserved]
        placed = self._place(rng, pool, spec.artifact_count, spec.enemy_count,
                             spec.allow_entity_overlap)
        if placed is None:
            return None
        artifact_cells, enemy_cells = placed

        artifacts = tuple(
            ArtifactDefinition(
                f"artifact-{i}", Position(*cell),
                rng.randint(spec.artifact_value_min, spec.artifact_value_max),
            )
            for i, cell in enumerate(artifact_cells)
        )
        enemies = tuple(
            EnemyDefinition(
                f"enemy-{i}", Position(*cell),
                rng.randint(spec.enemy_penalty_min, spec.enemy_penalty_max),
            )
            for i, cell in enumerate(enemy_cells)
        )
        return LevelDefinition(
            level_id=spec.level_id, profile_id=spec.profile_id, seed=seed,
            terrain=terrain, start=Position(*start), exit=Position(*exit_cell),
            character=CharacterDefinition(spec.agent_id),
            artifacts=artifacts, enemies=enemies, patrols=(),
        )

    def _choose_endpoints(self, spec, graph, floor, rng):
        # Tree families (straight, bent, branching) use leaf endpoints; general worlds do not.
        leaf_only = spec.terrain_spec.topology != TerrainTopology.GENERAL
        sources = [c for c in floor if not leaf_only or len(graph[c]) == 1]
        candidates = []
        for s in sources:
            dist = self._distances(graph, s)
            for e in sources:
                moves = dist.get(e)
                if (e != s and moves is not None
                        and spec.min_route_moves <= moves <= spec.max_route_moves
                        and moves + 1 <= spec.max_turns):  # moves plus the final EXIT
                    candidates.append((s, e))
        rng.shuffle(candidates)
        for s, e in candidates:
            if not spec.require_alternate_path or self._has_alternate(graph, s, e):
                return s, e
        return None

    @staticmethod
    def _place(rng, pool, artifact_count, enemy_count, overlap):
        if artifact_count + enemy_count <= len(pool):
            picked = rng.sample(pool, artifact_count + enemy_count)
            return picked[:artifact_count], picked[artifact_count:]
        if overlap and artifact_count <= len(pool) and enemy_count <= len(pool):
            return rng.sample(pool, artifact_count), rng.sample(pool, enemy_count)
        return None

    # ----- graph helpers ---------------------------------------------------

    @staticmethod
    def _graph(floor):
        cells = set(floor)
        return {
            cell: [(cell[0] + dr, cell[1] + dc) for dr, dc in _NEIGHBORS
                   if (cell[0] + dr, cell[1] + dc) in cells]
            for cell in floor
        }

    @staticmethod
    def _distances(graph, source, removed_edge=None):
        dist = {source: 0}
        queue = deque([source])
        while queue:
            cell = queue.popleft()
            for nb in graph[cell]:
                if nb in dist:
                    continue
                if removed_edge and {cell, nb} == removed_edge:
                    continue
                dist[nb] = dist[cell] + 1
                queue.append(nb)
        return dist

    def _has_alternate(self, graph, start, goal):
        """True if a second, different route exists between the endpoints.

        Two different routes exist exactly when removing some edge of one shortest route
        still leaves the endpoints connected.
        """
        parent = {start: None}
        queue = deque([start])
        while queue:
            cell = queue.popleft()
            for nb in graph[cell]:
                if nb not in parent:
                    parent[nb] = cell
                    queue.append(nb)
        cell = goal
        while parent[cell] is not None:
            edge = {cell, parent[cell]}
            if goal in self._distances(graph, start, removed_edge=edge):
                return True
            cell = parent[cell]
        return False
