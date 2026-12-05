"""Select one public action from each immutable world observation."""
import heapq

from src.api import Position, WorldAction, WorldActionType, WorldSnapshot

_MOVES = (
    (WorldActionType.MOVE_NORTH, -1, 0),
    (WorldActionType.MOVE_SOUTH, 1, 0),
    (WorldActionType.MOVE_WEST, 0, -1),
    (WorldActionType.MOVE_EAST, 0, 1),
)


def _key(position):
    return (position.row, position.column)


class AgentController:
    """A new controller is constructed for each run; arrival still needs EXIT."""

    def __init__(self) -> None:
        pass

    def choose_action(self, state: WorldSnapshot, agent_id: str) -> WorldAction:
        here = _key(state.agent_position)
        goal = _key(state.exit_position)
        statics, blocked = self._enemy_cells(state)

        cost, actions, first = self._search(state, here, statics, blocked)
        if goal not in cost:
            return WorldAction.wait()  # no route found

        target = self._best_artifact(state, here, goal, statics, blocked, cost, actions)
        if target is not None:
            artifact_id, art_cell = target
            if art_cell == here:
                # Standing on it is not enough: COLLECT must name the artifact.
                return WorldAction(WorldActionType.COLLECT, target_id=artifact_id)
            return self._to_action(first[art_cell])

        # Arrival alone is not completion: EXIT must be returned on the exit.
        if here == goal:
            return WorldAction(WorldActionType.EXIT)
        return self._to_action(first[goal])

    # ----- decisions -------------------------------------------------------

    def _best_artifact(self, state, here, goal, statics, blocked, cost_here, actions_here):
        """Pick the uncollected artifact with the best positive net gain, or None.

        Net gain = value - deduction_rate * (extra total cost versus exiting directly),
        where total cost is accepted actions plus encounter penalties, and COLLECT is
        one added action.
        """
        direct = cost_here[goal]
        collected = set(state.collected_artifact_ids)
        best = None  # (-gain, artifact_id, cell)
        for artifact in state.level.artifacts:
            if artifact.artifact_id in collected:
                continue
            cell = _key(artifact.position)
            if cell not in cost_here:
                continue
            cost_to_exit, actions_to_exit, _ = self._search(state, cell, statics, blocked)
            if goal not in cost_to_exit:
                continue
            extra = cost_here[cell] + cost_to_exit[goal] + 1 - direct
            # Stay inside the hard turn cap: route actions, COLLECT, then EXIT.
            used = state.turn + actions_here[cell] + 1 + actions_to_exit[goal] + 1
            if used > state.max_turns:
                continue
            gain = artifact.value - state.deduction_rate * extra
            if gain <= 0:
                continue
            candidate = (-gain, artifact.artifact_id, cell)
            if best is None or candidate < best:
                best = candidate
        if best is None:
            return None
        return best[1], best[2]

    # ----- helpers ---------------------------------------------------------

    def _enemy_cells(self, state):
        """Return ({cell: (enemy_id, penalty)} for engageable statics, {cells} blocked)."""
        penalties = {e.enemy_id: e.encounter_penalty for e in state.level.enemies}
        statics = {}
        blocked = set()
        for obs in state.enemy_observations:
            if obs.position is None:  # defeated static enemy
                continue
            if obs.phase is None and obs.enemy_id in penalties:
                statics[_key(obs.position)] = (obs.enemy_id, penalties[obs.enemy_id])
            else:  # patrols cannot be engaged: treat their current cell as blocked
                blocked.add(_key(obs.position))
        return statics, blocked

    def _search(self, state, start, statics, blocked):
        """Cheapest-total-cost search over floor cells.

        Entering a free cell costs 1 (one move). Entering a cell held by a static enemy
        costs 1 move + 1 ENGAGE action + its encounter penalty.
        Returns (cost, actions, first) keyed by (row, column); `first` is the first
        action of the cheapest route as (action_type, target_id).
        """
        cost = {start: 0}
        actions = {start: 0}
        first = {start: None}
        heap = [(0, 0, start)]
        while heap:
            c, a, cell = heapq.heappop(heap)
            if c > cost[cell] or (c == cost[cell] and a > actions[cell]):
                continue
            for action_type, d_row, d_col in _MOVES:
                nxt = (cell[0] + d_row, cell[1] + d_col)
                if nxt in blocked:
                    continue
                if not state.is_traversable(Position(nxt[0], nxt[1])):
                    continue
                if nxt in statics:
                    enemy_id, penalty = statics[nxt]
                    step_cost, step_actions = 2 + penalty, 2
                    step_first = (WorldActionType.ENGAGE, enemy_id)
                else:
                    step_cost, step_actions = 1, 1
                    step_first = (action_type, None)
                new = (c + step_cost, a + step_actions)
                if nxt not in cost or new < (cost[nxt], actions[nxt]):
                    cost[nxt], actions[nxt] = new
                    first[nxt] = step_first if cell == start else first[cell]
                    heapq.heappush(heap, (new[0], new[1], nxt))
        return cost, actions, first

    def _to_action(self, step):
        action_type, target_id = step
        if target_id is None:
            return WorldAction(action_type)
        return WorldAction(action_type, target_id=target_id)
