"""Four-neighbor A*: consistent Manhattan heuristic; terrain slope costs >= 1."""
import heapq
import numpy as np


def astar(accessible, start, goal, elevation=None):
    start, goal = tuple(start), tuple(goal)
    rows, cols = accessible.shape
    inside = lambda p: 0 <= p[0] < rows and 0 <= p[1] < cols
    if not inside(start) or not inside(goal) or not accessible[goal]:
        return None
    if start == goal:
        return []
    heuristic = lambda p: abs(p[0]-goal[0])+abs(p[1]-goal[1])
    queue = [(heuristic(start), 0., start)]
    costs, parents = {start: 0.}, {}
    while queue:
        _, cost, pos = heapq.heappop(queue)
        if cost > costs[pos]:
            continue
        if pos == goal:
            result = []
            while pos != start:
                result.append(pos)
                pos = parents[pos]
            return result[::-1]
        for dr, dc in ((-1, 0), (0, -1), (0, 1), (1, 0)):
            nxt = (pos[0]+dr, pos[1]+dc)
            if not inside(nxt) or not accessible[nxt]:
                continue
            edge = 1. if elevation is None else 1.+.15*abs(float(elevation[nxt]-elevation[pos]))
            new_cost = cost + edge
            if new_cost < costs.get(nxt, np.inf):
                costs[nxt], parents[nxt] = new_cost, pos
                heapq.heappush(queue, (new_cost+heuristic(nxt), new_cost, nxt))
    return None
