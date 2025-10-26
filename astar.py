import heapq

MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]

def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def astar(start, goal, grid, passable_values=None):
    if passable_values is None:
        passable_values = {0, 5, 4}  # empty, agent, gold allowed

    n = len(grid)
    m = len(grid[0])
    close_set = set()
    came_from = {}
    gscore = {start: 0}
    fscore = {start: heuristic(start, goal)}
    oheap = []
    heapq.heappush(oheap, (fscore[start], start))

    while oheap:
        _, current = heapq.heappop(oheap)
        if current == goal:
            data = []
            while current in came_from:
                data.append(current)
                current = came_from[current]
            data.append(start)
            return data[::-1]

        close_set.add(current)
        for i, j in MOVES:
            neighbor = current[0] + i, current[1] + j
            if 0 <= neighbor[0] < n and 0 <= neighbor[1] < m:
                try:
                    if grid[neighbor] not in passable_values:
                        continue
                except Exception:
                    # If grid isn't indexable this way, assume passable
                    pass
                tentative_g_score = gscore[current] + 1
                if neighbor in close_set and tentative_g_score >= gscore.get(neighbor, 0):
                    continue
                if tentative_g_score < gscore.get(neighbor, float('inf')):
                    came_from[neighbor] = current
                    gscore[neighbor] = tentative_g_score
                    fscore[neighbor] = tentative_g_score + heuristic(neighbor, goal)
                    heapq.heappush(oheap, (fscore[neighbor], neighbor))
    return None
