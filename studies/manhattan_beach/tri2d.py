"""Graded triangulation of a polygon with the boundary left exactly as given.

``graded(loop, size)`` meshes the inside of the closed polygon ``loop``
((n, 2), counter-clockwise or not, no repeated end) so that triangles have
edges about ``size(points (m, 2)) -> (m,)``. No point is ever added on the
polygon or on an ``inner`` constraint line, so two pieces that share a
polyline share its vertices, and the surface they make has no gap. Returns
the vertices, the triangles, and for the loop and each inner line the
indices of its points among the vertices.
"""
import numpy as np
import triangle as tr


def _areas(v, t):
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    return 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
                        - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))


def graded(loop, size, inner=(), min_angle=28.0, passes=12, quiet=True):
    loop = np.asarray(loop, float)
    n = len(loop)
    verts = [loop]
    segs = [np.column_stack([np.arange(n), np.roll(np.arange(n), -1)])]
    off, where = n, [np.arange(n)]
    for line in inner:
        # an inner line that ends ON the loop ends at the loop's own vertex
        line = np.asarray(line, float)
        ids = off + np.arange(len(line))
        keep = np.ones(len(line), bool)
        for end in (0, -1):
            d = np.hypot(*(loop - line[end]).T)
            if d.min() < 1e-6:
                ids[end], keep[end] = int(d.argmin()), False
        ids[keep] = off + np.arange(int(keep.sum()))
        verts.append(line[keep])
        segs.append(np.column_stack([ids[:-1], ids[1:]]))
        where.append(ids)
        off += int(keep.sum())
    pslg = dict(vertices=np.vstack(verts), segments=np.vstack(segs))
    # YY: no Steiner point on any segment
    mesh = tr.triangulate(pslg, f"pq{min_angle:.0f}YY" + ("Q" if quiet else ""))
    for _ in range(passes):
        v, t = mesh["vertices"], mesh["triangles"]
        want = 0.62 * size(v[t].mean(axis=1)) ** 2
        have = _areas(v, t)
        if np.all(have <= 1.3 * want):
            break
        mesh = tr.triangulate(
            dict(vertices=v, triangles=t, segments=mesh["segments"],
                 triangle_max_area=want.reshape(-1, 1)),
            f"rpq{min_angle:.0f}aYY" + ("Q" if quiet else ""))
    v, t = np.asarray(mesh["vertices"]), np.asarray(mesh["triangles"])
    if not np.allclose(v[:off], pslg["vertices"]):
        raise RuntimeError("triangle moved the input vertices")
    return v, t, where


def quality(v3, t):
    """(mean edge, min angle in degrees) per triangle of a 3-D mesh."""
    p = v3[t]
    e = np.stack([np.linalg.norm(p[:, (i + 1) % 3] - p[:, i], axis=1) for i in range(3)], 1)
    a, b, c = e[:, 0], e[:, 1], e[:, 2]
    cos = np.stack([(b * b + c * c - a * a) / (2 * b * c),
                    (a * a + c * c - b * b) / (2 * a * c),
                    (a * a + b * b - c * c) / (2 * a * b)], 1)
    return e.mean(axis=1), np.rad2deg(np.arccos(np.clip(cos, -1, 1))).min(axis=1)
