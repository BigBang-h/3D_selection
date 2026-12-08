"""Geometry and set metrics. All distances are metres, rotations radians internally."""
import numpy as np


def backproject(depth, intrinsics, stride=1):
    fx, fy, cx, cy = intrinsics
    v, u = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
    z = depth[::stride, ::stride]
    valid = np.isfinite(z) & (z > 0)
    return np.column_stack(((u[valid]-cx)*z[valid]/fx,
                            (v[valid]-cy)*z[valid]/fy, z[valid])).astype(np.float32)


def transform(points, camera_to_world):
    return points @ camera_to_world[:3, :3].T + camera_to_world[:3, 3]


def pair_geometry(poses):
    centers = poses[:, :3, 3]
    baseline = np.linalg.norm(centers[:, None]-centers[None], axis=-1)
    trace = np.einsum('iab,jab->ij', poses[:, :3, :3], poses[:, :3, :3])
    rotation = np.degrees(np.arccos(np.clip((trace-1)/2, -1, 1)))
    np.fill_diagonal(rotation, 0)
    return baseline, rotation


def pack_visibility(sets):
    universe = np.unique(np.concatenate(sets))
    bits = []
    for values in sets:
        mask = np.zeros(len(universe), dtype=np.uint8)
        mask[np.searchsorted(universe, values)] = 1
        bits.append(int.from_bytes(np.packbits(mask, bitorder='little').tobytes(), 'little'))
    return universe, bits


def overlap_matrix(bits):
    result = np.eye(len(bits), dtype=np.float64)
    for i in range(len(bits)):
        for j in range(i):
            union = (bits[i] | bits[j]).bit_count()
            result[i, j] = result[j, i] = (bits[i] & bits[j]).bit_count()/union if union else 0
    return result


def union_count(indices, bits):
    value = 0
    for index in indices:
        value |= bits[int(index)]
    return value.bit_count()


def components(matrix, threshold):
    seen = set()
    count = 0
    for start in range(len(matrix)):
        if start in seen:
            continue
        count += 1
        stack = [start]
        seen.add(start)
        while stack:
            i = stack.pop()
            for j in np.flatnonzero(matrix[i] > threshold):
                if int(j) not in seen:
                    seen.add(int(j))
                    stack.append(int(j))
    return count


def maximum_spanning_tree(matrix):
    """Largest-overlap spanning tree; report overlap weights, not distances."""
    n = len(matrix)
    selected = {0}
    weights = []
    while len(selected) < n:
        options = [(matrix[i, j], j) for i in selected for j in range(n) if j not in selected]
        weight, j = max(options)
        weights.append(float(weight))
        selected.add(j)
    return weights
