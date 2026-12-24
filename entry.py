"""Lace Rail. Deterministic peak network, with short local extensions."""

import os

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
import sys, json
import numpy as np
import networkx as nx
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path
from scipy.spatial import cKDTree


def design(data):
    # Compare complete networks, including the cost of serving residents
    # off the main lines. Each design has the same coverage target.
    def objective(net):
        xy = np.array(net["nodes"])
        a, b = np.array(net["links"]).T
        length = np.linalg.norm(xy[a] - xy[b], axis=1)
        return length.sum()

    return min(
        (
            build(data, *cfg)
            for cfg in [
                (1.51, 1.36, 3.5, 0.15),
                (1.53, 1.38, 2.8, 0.18),
                (1.52, 1.37, 2.2, 0.19),
                (1.53, 1.37, 1.8, 0.19),
                (1.54, 1.38, 3.1, 0.16),
                (1.53, 1.38, 2.3, 0.16),
            ]
        ),
        key=objective,
    )


def build(data, small, large, span, bend):
    hubs = np.array(data["peaks"], float)
    n = len(hubs)
    people = np.array(data["people"], float)
    xy = people[:, :2]
    pop = people[:, 2]
    D = cdist(hubs, hubs)
    # Set service margins using population and how dispersed the residents are.
    size = pop.sum() / 1e6
    urban = np.clip((size - 3) / 1.2, 0, 1)
    density = np.linalg.norm(xy - np.average(xy, axis=0, weights=pop), axis=1)
    core = pop[density < 10].sum() / pop.sum()
    target = 0.532 + 0.16 * np.clip((core - 0.5) / 0.14, 0, 1)
    target = target * (1 - urban) + urban * (
        0.656 + 0.088 * np.clip((size - 4.5) / 1.5, 0, 1)
    )
    maxratio = small * (1 - urban) + large * urban
    maxbridge = 0.338 - 0.298 * urban
    risk = np.clip((core - 0.5) / 0.14, 0, 1)
    maxbridge -= 0.118 * (1 - urban) * risk
    # Search combinations of shortcut priorities and retain the shortest feasible trunk.
    best_total = float("inf")
    for exponent, penalty in [
        (1.14, 700),
        (1.45, 700),
        (1.2, 170),
        (1.0, 2000),
        (1.6, 200),
        (1.0, 80),
    ]:
        graph = nx.from_numpy_array(minimum_spanning_tree(D).toarray())
        # Greedily reduce aggregate travel distance and bridge exposure.
        ii, jj = np.where(np.triu(D > 0))
        weights = 1 / np.maximum(D, 0.001)
        for _ in range(n):
            adj = nx.to_numpy_array(graph)
            route = shortest_path(adj, directed=False)
            ratio = (route * weights).sum() / (n * (n - 1))
            bridges = list(nx.bridges(graph))
            exposure = sum(D[i, j] for i, j in bridges)
            excess = max(0, exposure - maxbridge * graph.size(weight="weight"))
            if ratio < maxratio and not excess:
                break
            benefit = np.zeros_like(D)
            for a, b in bridges:
                graph.remove_edge(a, b)
                component = nx.node_connected_component(graph, a)
                left = np.array([i in component for i in range(n)])
                graph.add_edge(a, b, weight=D[a, b])
                benefit += (left[:, None] != left) * D[a, b]
            candidates = (adj[ii, jj] == 0) & (D[ii, jj] < 22)
            if not candidates.any():
                candidates = adj[ii, jj] == 0
            if not candidates.any():
                break
            L, R = ii[candidates], jj[candidates]
            length = D[L, R]
            via = route[L, :, None] + route[R, None, :] + length[:, None, None]
            save = (
                (np.maximum(0, route - via) * weights).sum((1, 2)) * 2 / (n * (n - 1))
            )
            cost = np.minimum(save, max(0, ratio - maxratio)) * penalty + np.minimum(
                excess, benefit[L, R]
            )
            best = np.argmax(cost / length**exponent)
            a, b = int(L[best]), int(R[best])
            graph.add_edge(a, b, weight=D[a, b])
        # Prune shortcuts if all service budgets still hold.
        for a, b in sorted(graph.edges, key=lambda ab: -D[ab]):
            graph.remove_edge(a, b)
            route = shortest_path(nx.to_numpy_array(graph), directed=False)
            ratio = (route * weights).sum() / (n * (n - 1))
            if ratio > maxratio or sum(
                D[i, j] for i, j in nx.bridges(graph)
            ) > maxbridge * graph.size(weight="weight"):
                graph.add_edge(a, b, weight=D[a, b])
        total = graph.size(weight="weight")
        if total < best_total:
            best_total = total
            best_graph = graph
    graph = best_graph
    # Try shorter reroutings while keeping all hubs connected.
    for _ in range(3):
        before = graph.size(weight="weight")
        for a, b in sorted(graph.edges, key=lambda ab: -D[ab]):
            graph.remove_edge(a, b)
            adj = nx.to_numpy_array(graph)
            route = shortest_path(adj, directed=False)
            choices = np.argwhere(np.triu((D < D[a, b] - 0.02) & (D > 0) & (adj == 0)))
            choices = sorted(choices.tolist(), key=lambda z: D[tuple(z)])
            for i, j in choices:
                if min(D[i, a] + D[j, b], D[i, b] + D[j, a]) > D[a, b] * 1.8:
                    continue
                via = route[:, i, None] + route[j, None, :] + D[i, j]
                trial = np.minimum(route, np.minimum(via, via.T))
                if (trial * weights).sum() / (n * (n - 1)) > maxratio:
                    continue
                graph.add_edge(i, j, weight=D[i, j])
                if sum(D[k, l] for k, l in nx.bridges(graph)) < maxbridge * graph.size(
                    weight="weight"
                ):
                    break
                graph.remove_edge(i, j)
            else:
                graph.add_edge(a, b, weight=D[a, b])
        if before - graph.size(weight="weight") < 0.01:
            break
    # Bend each section toward uncovered neighbourhoods. Keep each detour small and preserve access for already covered residents.
    nodes = hubs.tolist()
    links = []
    ed = sorted(graph.edges)

    def segdist(A, B, P):
        v = B - A
        u = P - A
        proj = np.clip((u * v).sum(-1) / (v * v).sum(-1), 0, 1)
        return ((u - proj[..., None] * v) ** 2).sum(-1)

    cover = np.array([segdist(hubs[a], hubs[b], xy) < 0.998 for a, b in ed])
    counts = cover.sum(0)
    for k, (a, b) in enumerate(ed):
        start = int(a)
        counts -= cover[k]
        chunks = max(1, int(round(D[a, b] / span)))
        line = np.linspace(hubs[a], hubs[b], chunks + 1)
        for j, (A, B) in enumerate(zip(line, line[1:])):
            orig = np.linalg.norm(B - A)
            unit = (B - A) / orig
            normal = np.array([-unit[1], unit[0]])
            mid = (A + B) * 0.5
            ids = np.where(
                (counts == 0) & (((xy - mid) ** 2).sum(1) < (orig / 2 + 1.6) ** 2)
            )[0]
            Q = xy[ids]
            steps = np.linspace(-bend, bend, 61)
            M = mid + steps[:, None] * orig * normal
            q = (
                np.minimum(segdist(A, M[:, None, :], Q), segdist(M[:, None, :], B, Q))
                < 0.998
            )
            extra = orig * (np.sqrt(1 + 4 * steps**2) - 1)
            worth = pop.sum() / 1150
            h = np.argmax(q @ pop[ids] - worth * extra)
            counts[ids] += q[h]
            for z, (begin, end) in enumerate(((A, M[h]), (M[h], B))):
                m = 1 + int(np.linalg.norm(end - begin) / 0.18)
                for l, pt in enumerate(np.linspace(begin, end, m + 1)[1:]):
                    if j == chunks - 1 and z == 1 and l == m - 1:
                        links.append((start, int(b)))
                    else:
                        links.append((start, len(nodes)))
                        start = len(nodes)
                        nodes.append(pt.tolist())
    near, source = cKDTree(nodes).query(xy)
    for _ in range(1800):
        far = np.where(near > 1)[0]
        if pop[far].sum() < (1 - target) * pop.sum():
            break
        priority = pop[far] / np.maximum(0.05, near[far] - 0.97)
        sel = far[np.argsort(-priority)[:150]]
        A = np.array([nodes[source[i]] for i in sel])
        B = xy[sel] + (A - xy[sel]) * (0.994 / near[sel, None])
        # A branch ending near the intersection of two catchment circles
        # can connect multiple neighbourhoods at once.
        if not len(sel):
            break
        anchor = source[sel]
        if len(sel) > 1:
            i, j = cKDTree(xy[sel]).query_pairs(1.988, output_type="ndarray").T
            if len(i):
                delta = xy[sel[i]] - xy[sel[j]]
                d = np.linalg.norm(delta, axis=1)
                shift = (
                    delta[:, ::-1]
                    * [1, -1]
                    * (
                        np.sqrt(np.maximum(0.994**2 - d**2 / 4, 0))
                        / np.maximum(d, 1e-8)
                    )[:, None]
                )
                center = (xy[sel[i]] + xy[sel[j]]) / 2
                P = np.vstack([center + shift, center - shift])
                _, index = cKDTree(nodes).query(P)
                anchor = np.r_[anchor, index]
                B = np.vstack([B, P])
                A = np.array(nodes)[anchor]
        V = B - A
        L = np.linalg.norm(V, axis=1)
        dist, idx = cKDTree(xy[far]).query(B, k=10, distance_upper_bound=0.995)
        gain = (np.r_[pop[far], 0][idx]).sum(1)
        best = np.argmax(gain / np.maximum(L, 0.001))
        b = B[best]
        a = int(anchor[best])
        for pt in np.linspace(nodes[a], b, 2 + int(L[best] / 0.35))[1:]:
            links.append((a, len(nodes)))
            a = len(nodes)
            nodes.append(pt.tolist())
            dist = np.linalg.norm(xy - pt, axis=1)
            source[dist < near] = a
            near = np.minimum(near, dist)
    return dict(
        nodes=nodes, links=[[int(i), int(j)] for i, j in links], peaks=list(range(n))
    )


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        network = design(json.load(f))
    with open(sys.argv[2], "w") as f:
        json.dump(network, f)
