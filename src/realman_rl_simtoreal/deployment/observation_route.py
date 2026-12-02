"""在实测关节限位和工位几何中搜索到观察位的分段 MoveJ 路径。"""

import numpy as np


def joint_edge_samples(start, end, spacing):
    samples = max(2, int(np.ceil(np.max(abs(end - start)) / spacing)) + 1)
    return np.linspace(start, end, samples)


def find_observation_route(start, goal, low, high, edge_is_safe):
    """优先走直达和经零位路径，再进行有界的双向 RRT-Connect 搜索。"""
    if edge_is_safe(start, goal):
        return 'direct', [goal]
    zero = np.zeros_like(start)
    if np.all((low <= zero) & (zero <= high)) and edge_is_safe(start, zero) and edge_is_safe(zero, goal):
        return 'via_zero', [zero, goal]
    if not edge_is_safe(start, start) or not edge_is_safe(goal, goal):
        return None, []

    # 固定种子便于用同一批回读复现离线路径选择。
    rng = np.random.default_rng(0)
    step = np.deg2rad(12.)
    trees = (([start], [-1]), ([goal], [-1]))

    def extend(tree, toward):
        nodes, parents = tree
        index = int(np.argmin(np.max(abs(np.asarray(nodes) - toward), axis=1)))
        nearest = nodes[index]
        distance = np.max(abs(toward - nearest))
        if distance <= 1e-12:
            return index, True
        point = toward if distance <= step else nearest + (toward - nearest) * (step / distance)
        if not edge_is_safe(nearest, point):
            return None, False
        nodes.append(point)
        parents.append(index)
        return len(nodes) - 1, distance <= step

    def to_root(tree, index):
        nodes, parents = tree
        points = []
        while index >= 0:
            points.append(nodes[index])
            index = parents[index]
        return points

    for attempt in range(360):
        side = attempt % 2
        active, other = trees[side], trees[1 - side]
        sample = other[0][0] if attempt % 5 == 0 else rng.uniform(low, high)
        index, _ = extend(active, sample)
        if index is None:
            continue
        point = active[0][index]
        paired, joined = extend(other, point)
        while paired is not None and not joined:
            paired, joined = extend(other, point)
        if not joined:
            continue
        backward = to_root(active, index)
        forward = to_root(other, paired)
        path = backward[::-1] + forward[1:] if side == 0 else forward[::-1] + backward[1:]
        route = []
        index = 0
        while index < len(path) - 1:
            for next_index in range(len(path) - 1, index, -1):
                if edge_is_safe(path[index], path[next_index]):
                    route.append(path[next_index])
                    index = next_index
                    break
            else:
                return None, []
        return 'rrt_connect', route
    return None, []
