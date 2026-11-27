"""Mesh mask computation and UV baking (AO, curvature, world-up, height, edges, cavity)."""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt
import trimesh

from lepa.diagnostics import Diagnostic, make_response
from lepa.io_utils import elapsed_ms


def _fibonacci_hemisphere(n: int) -> np.ndarray:
    """Deterministic cosine-weighted hemisphere directions in local +Z frame."""
    idx = np.arange(n, dtype=np.float64) + 0.5
    z = np.sqrt(idx / n)
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    phi = 2.0 * np.pi * idx * (2.0 / (1.0 + math.sqrt(5.0)))
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), z])


def _orthonormal_bases(normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Construct deterministic tangent and bitangent vectors for unit normals."""
    up = np.where(np.abs(normals[:, 1:2]) < 0.9, np.array([[0.0, 1.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]))
    t = np.cross(up, normals)
    t_norm = np.linalg.norm(t, axis=1, keepdims=True)
    t = t / np.maximum(t_norm, 1e-8)
    b = np.cross(normals, t)
    return t, b


def _point_to_segments_min_dist(points: np.ndarray, seg_a: np.ndarray, seg_b: np.ndarray) -> np.ndarray:
    """Compute minimum Euclidean distance from each point (N, 3) to segments (E, 3)."""
    if len(seg_a) == 0:
        return np.full(len(points), np.inf, dtype=np.float64)
    ab = seg_b - seg_a
    ab_len2 = np.maximum(np.sum(ab * ab, axis=1), 1e-12)
    min_d2 = np.full(len(points), np.inf, dtype=np.float64)
    chunk = 2048
    for s in range(0, len(points), chunk):
        p = points[s : s + chunk]  # (C, 3)
        ap = p[:, None, :] - seg_a[None, :, :]  # (C, E, 3)
        t = np.clip(np.sum(ap * ab[None, :, :], axis=2) / ab_len2[None, :], 0.0, 1.0)
        proj = seg_a[None, :, :] + t[:, :, None] * ab[None, :, :]
        d2 = np.sum((p[:, None, :] - proj) ** 2, axis=2)
        min_d2[s : s + chunk] = np.min(d2, axis=1)
    return np.sqrt(min_d2)


def _compute_edge_fields(
    geo_mesh: trimesh.Trimesh,
    points: np.ndarray,
    edge_angle_deg: float,
    edge_radius_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute convex_curvature, concave_curvature, and distance_to_edges for sample points."""
    adj = geo_mesh.face_adjacency
    angles = geo_mesh.face_adjacency_angles
    edges = geo_mesh.face_adjacency_edges
    if len(adj) == 0:
        zeros = np.zeros(len(points), dtype=np.float32)
        return zeros, zeros, np.ones(len(points), dtype=np.float32)

    centroids = geo_mesh.triangles_center
    fnormals = geo_mesh.face_normals
    c1 = centroids[adj[:, 0]]
    c2 = centroids[adj[:, 1]]
    n1 = fnormals[adj[:, 0]]
    signed = np.sum((c2 - c1) * n1, axis=1)

    thresh = math.radians(edge_angle_deg)
    sharp_mask = angles > thresh
    convex_mask = sharp_mask & (signed < -1e-6)
    concave_mask = sharp_mask & (signed > 1e-6)

    verts = geo_mesh.vertices
    band = max(edge_radius_m * 0.35, 1e-5)

    def _edge_response(mask: np.ndarray) -> np.ndarray:
        if not np.any(mask):
            return np.zeros(len(points), dtype=np.float32)
        e_idx = edges[mask]
        d = _point_to_segments_min_dist(points, verts[e_idx[:, 0]], verts[e_idx[:, 1]])
        # Sharp dihedral weights normalized against pi/2
        return np.exp(-((d / band) ** 2)).astype(np.float32)

    conv = _edge_response(convex_mask)
    conc = _edge_response(concave_mask)

    if np.any(sharp_mask):
        e_all = edges[sharp_mask]
        d_all = _point_to_segments_min_dist(points, verts[e_all[:, 0]], verts[e_all[:, 1]])
        dist_norm = np.clip(d_all / max(edge_radius_m, 1e-5), 0.0, 1.0).astype(np.float32)
    else:
        dist_norm = np.ones(len(points), dtype=np.float32)

    return conv, conc, dist_norm


def _moller_trumbore_min_t(
    origins: np.ndarray,
    dirs: np.ndarray,
    v0: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
) -> np.ndarray:
    """Vectorized Moller-Trumbore ray-triangle min hit distance (inf on miss) in float32."""
    n_rays = len(origins)
    min_t = np.full(n_rays, np.inf, dtype=np.float32)
    chunk = 4096
    eps = 1e-6
    for s in range(0, n_rays, chunk):
        o = origins[s : s + chunk, None, :]  # (B, 1, 3)
        d = dirs[s : s + chunk, None, :]  # (B, 1, 3)
        h = np.cross(d, e2[None, :, :])  # (B, F, 3)
        a = np.sum(e1[None, :, :] * h, axis=2)  # (B, F)
        valid = np.abs(a) > eps
        inv_a = np.where(valid, 1.0 / np.where(valid, a, 1.0), 0.0)
        tvec = o - v0[None, :, :]
        u = np.sum(tvec * h, axis=2) * inv_a
        valid &= (u >= 0.0) & (u <= 1.0)
        q = np.cross(tvec, e1[None, :, :])
        v = np.sum(d * q, axis=2) * inv_a
        valid &= (v >= 0.0) & ((u + v) <= 1.0)
        t = np.sum(e2[None, :, :] * q, axis=2) * inv_a
        valid &= t > eps
        t_masked = np.where(valid, t, np.inf)
        min_t[s : s + chunk] = np.min(t_masked, axis=1)
    return min_t


def _compute_ray_ao(
    geo_mesh: trimesh.Trimesh,
    points: np.ndarray,
    normals: np.ndarray,
    n_samples: int,
    max_dist: float | None,
    eps: float,
) -> np.ndarray:
    """Cast deterministic cosine-weighted hemisphere rays."""
    dirs_local = _fibonacci_hemisphere(n_samples)
    t_vec, b_vec = _orthonormal_bases(normals)

    dirs_world = (
        dirs_local[None, :, 0:1] * t_vec[:, None, :]
        + dirs_local[None, :, 1:2] * b_vec[:, None, :]
        + dirs_local[None, :, 2:3] * normals[:, None, :]
    )
    origins = np.broadcast_to((points + normals * eps)[:, None, :], dirs_world.shape)

    n_pts = len(points)
    flat_o = origins.reshape(-1, 3).astype(np.float32)
    flat_d = dirs_world.reshape(-1, 3).astype(np.float32)

    if len(geo_mesh.faces) <= 512:
        tris = geo_mesh.vertices[geo_mesh.faces].astype(np.float32)
        v0 = tris[:, 0, :]
        e1 = tris[:, 1, :] - v0
        e2 = tris[:, 2, :] - v0
        min_t = _moller_trumbore_min_t(flat_o, flat_d, v0, e1, e2)
        if max_dist is None:
            occluded = np.isfinite(min_t)
        else:
            occluded = min_t <= float(max_dist)
        vis = (~occluded).reshape(n_pts, n_samples).astype(np.float32)
        return vis.mean(axis=1)


def _compute_ray_ao_and_cavity(
    geo_mesh: trimesh.Trimesh,
    points: np.ndarray,
    normals: np.ndarray,
    n_samples: int,
    max_dist: float | None,
    cavity_dist: float,
    eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute AO and short-range cavity in a single raycast pass."""
    dirs_local = _fibonacci_hemisphere(n_samples)
    t_vec, b_vec = _orthonormal_bases(normals)

    dirs_world = (
        dirs_local[None, :, 0:1] * t_vec[:, None, :]
        + dirs_local[None, :, 1:2] * b_vec[:, None, :]
        + dirs_local[None, :, 2:3] * normals[:, None, :]
    )
    origins = np.broadcast_to((points + normals * eps)[:, None, :], dirs_world.shape)

    n_pts = len(points)
    flat_o = origins.reshape(-1, 3).astype(np.float32)
    flat_d = dirs_world.reshape(-1, 3).astype(np.float32)

    if len(geo_mesh.faces) <= 512:
        tris = geo_mesh.vertices[geo_mesh.faces].astype(np.float32)
        v0 = tris[:, 0, :]
        e1 = tris[:, 1, :] - v0
        e2 = tris[:, 2, :] - v0
        min_t = _moller_trumbore_min_t(flat_o, flat_d, v0, e1, e2)
        ao_occ = np.isfinite(min_t) if max_dist is None else (min_t <= float(max_dist))
        cav_occ = min_t <= float(cavity_dist)
        ao = (~ao_occ).reshape(n_pts, n_samples).astype(np.float32).mean(axis=1)
        cav = (~cav_occ).reshape(n_pts, n_samples).astype(np.float32).mean(axis=1)
        return ao, cav

    locs, ray_idx, _ = geo_mesh.ray.intersects_location(flat_o, flat_d, multiple_hits=False)
    ao_occ = np.zeros(len(flat_o), dtype=bool)
    cav_occ = np.zeros(len(flat_o), dtype=bool)
    if len(ray_idx) > 0:
        dists = np.linalg.norm(locs - flat_o[ray_idx], axis=1)
        if max_dist is None:
            ao_occ[ray_idx] = True
        else:
            ao_occ[ray_idx[dists <= max_dist]] = True
        cav_occ[ray_idx[dists <= cavity_dist]] = True
    ao = (~ao_occ).reshape(n_pts, n_samples).astype(np.float32).mean(axis=1)
    cav = (~cav_occ).reshape(n_pts, n_samples).astype(np.float32).mean(axis=1)
    return ao, cav

    intersector = geo_mesh.ray
    if max_dist is None:
        hits = intersector.intersects_any(flat_o, flat_d)
        vis = (~hits).reshape(n_pts, n_samples).astype(np.float32)
    else:
        locs, ray_idx, _ = intersector.intersects_location(flat_o, flat_d, multiple_hits=False)
        occluded = np.zeros(len(flat_o), dtype=bool)
        if len(ray_idx) > 0:
            dists = np.linalg.norm(locs - flat_o[ray_idx], axis=1)
            hit_within = ray_idx[dists <= max_dist]
            occluded[hit_within] = True
        vis = (~occluded).reshape(n_pts, n_samples).astype(np.float32)

    return vis.mean(axis=1)


def _compute_ray_ao_and_cavity(
    geo_mesh: trimesh.Trimesh,
    points: np.ndarray,
    normals: np.ndarray,
    n_samples: int,
    max_dist: float | None,
    cavity_dist: float,
    eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute AO and short-range cavity in a single raycast pass."""
    dirs_local = _fibonacci_hemisphere(n_samples)
    t_vec, b_vec = _orthonormal_bases(normals)

    dirs_world = (
        dirs_local[None, :, 0:1] * t_vec[:, None, :]
        + dirs_local[None, :, 1:2] * b_vec[:, None, :]
        + dirs_local[None, :, 2:3] * normals[:, None, :]
    )
    origins = np.broadcast_to((points + normals * eps)[:, None, :], dirs_world.shape)

    n_pts = len(points)
    flat_o = origins.reshape(-1, 3).astype(np.float32)
    flat_d = dirs_world.reshape(-1, 3).astype(np.float32)

    if len(geo_mesh.faces) <= 512:
        tris = geo_mesh.vertices[geo_mesh.faces].astype(np.float32)
        v0 = tris[:, 0, :]
        e1 = tris[:, 1, :] - v0
        e2 = tris[:, 2, :] - v0
        min_t = _moller_trumbore_min_t(flat_o, flat_d, v0, e1, e2)
        ao_occ = np.isfinite(min_t) if max_dist is None else (min_t <= float(max_dist))
        cav_occ = min_t <= float(cavity_dist)
        ao = (~ao_occ).reshape(n_pts, n_samples).astype(np.float32).mean(axis=1)
        cav = (~cav_occ).reshape(n_pts, n_samples).astype(np.float32).mean(axis=1)
        return ao, cav

    locs, ray_idx, _ = geo_mesh.ray.intersects_location(flat_o, flat_d, multiple_hits=False)
    ao_occ = np.zeros(len(flat_o), dtype=bool)
    cav_occ = np.zeros(len(flat_o), dtype=bool)
    if len(ray_idx) > 0:
        dists = np.linalg.norm(locs - flat_o[ray_idx], axis=1)
        if max_dist is None:
            ao_occ[ray_idx] = True
        else:
            ao_occ[ray_idx[dists <= max_dist]] = True
        cav_occ[ray_idx[dists <= cavity_dist]] = True
    ao = (~ao_occ).reshape(n_pts, n_samples).astype(np.float32).mean(axis=1)
    cav = (~cav_occ).reshape(n_pts, n_samples).astype(np.float32).mean(axis=1)
    return ao, cav


def _rasterize_uv_surface(mesh: trimesh.Trimesh, resolution: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize mesh triangles into UV space returning (valid_mask, world_pos, world_normal)."""
    uvs = np.asarray(mesh.visual.uv, dtype=np.float64)
    faces = mesh.faces
    verts = mesh.vertices
    fnormals = mesh.face_normals

    valid = np.zeros((resolution, resolution), dtype=bool)
    pos_map = np.zeros((resolution, resolution, 3), dtype=np.float64)
    nrm_map = np.zeros((resolution, resolution, 3), dtype=np.float64)

    for fid, f in enumerate(faces):
        uv0, uv1, uv2 = uvs[f[0]], uvs[f[1]], uvs[f[2]]
        # Convert UV (u right, v up) -> pixel coords (px right, py down)
        x0, y0 = uv0[0] * (resolution - 1), (1.0 - uv0[1]) * (resolution - 1)
        x1, y1 = uv1[0] * (resolution - 1), (1.0 - uv1[1]) * (resolution - 1)
        x2, y2 = uv2[0] * (resolution - 1), (1.0 - uv2[1]) * (resolution - 1)

        min_x = max(0, int(math.floor(min(x0, x1, x2))))
        max_x = min(resolution - 1, int(math.ceil(max(x0, x1, x2))))
        min_y = max(0, int(math.floor(min(y0, y1, y2))))
        max_y = min(resolution - 1, int(math.ceil(max(y0, y1, y2))))
        if max_x < min_x or max_y < min_y:
            continue

        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-12:
            continue

        py, px = np.mgrid[min_y : max_y + 1, min_x : max_x + 1]
        w0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / denom
        w1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue

        ry = py[inside]
        rx = px[inside]
        bw0 = w0[inside][:, None]
        bw1 = w1[inside][:, None]
        bw2 = w2[inside][:, None]
        v0, v1, v2 = verts[f[0]], verts[f[1]], verts[f[2]]
        valid[ry, rx] = True
        pos_map[ry, rx] = bw0 * v0 + bw1 * v1 + bw2 * v2
        nrm_map[ry, rx] = fnormals[fid]

    return valid, pos_map, nrm_map


def _pad_uv_mask(img: np.ndarray, valid_mask: np.ndarray, padding_px: int) -> np.ndarray:
    """Dilate valid UV texels outward up to padding_px pixels deterministically."""
    if padding_px <= 0 or np.all(valid_mask) or not np.any(valid_mask):
        return img
    dists, indices = distance_transform_edt(~valid_mask, return_distances=True, return_indices=True)
    padded = img.copy()
    fill = (~valid_mask) & (dists <= float(padding_px))
    padded[fill] = img[indices[0][fill], indices[1][fill]]
    return padded


def bake_mesh_masks(
    mesh_path: str | Path,
    resolution: int = 512,
    padding_px: int = 8,
    ao_samples: int = 32,
    ray_length_m: float | None = None,
    edge_angle_deg: float = 15.0,
    edge_radius_m: float | None = None,
    up_axis: tuple[float, float, float] = (0.0, 1.0, 0.0),
) -> dict[str, Any]:
    """Compute mesh masks and bake to UV space with padding, or report has_uvs=False."""
    t0 = time.perf_counter()
    mp = Path(mesh_path)
    if not mp.exists():
        return make_response(
            ok=False,
            data=None,
            diagnostics=[
                Diagnostic(
                    code="MISSING_MESH",
                    path=str(mp),
                    message=f"Mesh file '{mp}' does not exist.",
                    expected="existing .obj or .glb/.gltf mesh",
                    got="<missing>",
                    fix="Provide a valid mesh file path.",
                )
            ],
            cost={"ms": elapsed_ms(t0)},
        )

    loaded = trimesh.load(str(mp), force="mesh", process=False)
    if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
        return make_response(
            ok=False,
            data=None,
            diagnostics=[
                Diagnostic(
                    code="INVALID_MESH",
                    path=str(mp),
                    message=f"Failed to load a valid triangle mesh from '{mp}'.",
                    expected="non-empty triangle mesh",
                    got=type(loaded).__name__,
                    fix="Export a valid triangulated OBJ or glTF mesh.",
                )
            ],
            cost={"ms": elapsed_ms(t0)},
        )

    has_uvs = (
        hasattr(loaded.visual, "uv")
        and loaded.visual.uv is not None
        and len(loaded.visual.uv) == len(loaded.vertices)
    )
    if not has_uvs:
        return make_response(
            ok=True,
            data={
                "has_uvs": False,
                "triplanar_required": True,
                "masks": {},
                "resolution": resolution,
            },
            diagnostics=[],
            cost={"ms": elapsed_ms(t0)},
        )

    geo_mesh = trimesh.Trimesh(
        vertices=np.asarray(loaded.vertices, dtype=np.float64).copy(),
        faces=np.asarray(loaded.faces, dtype=np.int64).copy(),
        process=True,
    )

    bbox_diag = float(np.linalg.norm(geo_mesh.bounds[1] - geo_mesh.bounds[0]))
    bbox_diag = max(bbox_diag, 1e-4)
    eff_edge_rad = float(edge_radius_m) if edge_radius_m is not None else 0.10 * bbox_diag
    cavity_rad = 0.25 * bbox_diag
    eps = 1e-3 * bbox_diag

    valid, pos_map, nrm_map = _rasterize_uv_surface(loaded, resolution)
    pts = pos_map[valid]
    nrms = nrm_map[valid]
    n_norms = np.linalg.norm(nrms, axis=1, keepdims=True)
    nrms = nrms / np.maximum(n_norms, 1e-8)

    ao_pts, cavity_pts = _compute_ray_ao_and_cavity(
        geo_mesh,
        pts,
        nrms,
        n_samples=ao_samples,
        max_dist=ray_length_m,
        cavity_dist=cavity_rad,
        eps=eps,
    )
    conv_pts, conc_pts, dist_e_pts = _compute_edge_fields(geo_mesh, pts, edge_angle_deg=edge_angle_deg, edge_radius_m=eff_edge_rad)

    up_vec = np.asarray(up_axis, dtype=np.float64)
    up_vec = up_vec / np.maximum(np.linalg.norm(up_vec), 1e-8)
    world_up_pts = np.clip(pts @ np.zeros(3) + (nrms @ up_vec), 0.0, 1.0).astype(np.float32)

    y_min = float(geo_mesh.bounds[0][1])
    y_max = float(geo_mesh.bounds[1][1])
    height_pts = np.clip((pts[:, 1] - y_min) / max(y_max - y_min, 1e-8), 0.0, 1.0).astype(np.float32)

    point_masks = {
        "ao": ao_pts.astype(np.float32),
        "cavity": cavity_pts.astype(np.float32),
        "convex_curvature": conv_pts.astype(np.float32),
        "concave_curvature": conc_pts.astype(np.float32),
        "world_up": world_up_pts,
        "height": height_pts,
        "distance_to_edges": dist_e_pts.astype(np.float32),
    }

    baked: dict[str, np.ndarray] = {}
    for name, vals in point_masks.items():
        canvas = np.zeros((resolution, resolution), dtype=np.float32)
        canvas[valid] = vals
        baked[name] = _pad_uv_mask(canvas, valid, padding_px)

    return make_response(
        ok=True,
        data={
            "has_uvs": True,
            "triplanar_required": False,
            "resolution": resolution,
            "padding_px": padding_px,
            "masks": baked,
            "valid_mask": valid,
            "sample_points": pts,
            "point_masks": point_masks,
        },
        diagnostics=[],
        cost={"ms": elapsed_ms(t0)},
    )
