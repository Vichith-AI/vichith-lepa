"""Tests for mesh mask generation: cube-with-groove AO/curvature, padding, and no-UV triplanar mode."""

from pathlib import Path
import numpy as np
import trimesh

from lepa.document import SCHEMA_VERSION, build_openpbr_mtlx
from lepa.masks import bake_mesh_masks


def _make_cube_with_groove_mesh(include_uvs: bool = True) -> trimesh.Trimesh:
    """Build a watertight cube [-1, 1]^3 with a rectangular groove on +Y (x in [-0.3, 0.3], y down to 0.4).

    Extrudes the 2D (x, y) cross-section along z in [-1, 1] and triangulates cleanly.
    """
    # Cross-section in XY (CCW around outward normal when extruded along Z)
    profile = np.array(
        [
            [-1.0, -1.0],
            [1.0, -1.0],
            [1.0, 1.0],
            [0.3, 1.0],
            [0.3, 0.4],
            [-0.3, 0.4],
            [-0.3, 1.0],
            [-1.0, 1.0],
        ],
        dtype=np.float64,
    )
    # Build prism triangles directly in XY extruded along Z in [-1, 1] without shapely.

    # Wait: avoid shapely dependency by constructing prism triangles directly!
    n = len(profile)
    # Subdivide long segments slightly so vertex curvature + barycentric interpolation work cleanly,
    # OR rely on per-texel + edge-field evaluation! Let's build crisp prism with z in [-1, 1].
    verts_front = np.column_stack([profile, np.full(n, 1.0)])
    verts_back = np.column_stack([profile, np.full(n, -1.0)])
    vertices = np.vstack([verts_front, verts_back])  # 0..n-1 front, n..2n-1 back

    faces = []
    # Side walls (outward normals for CCW XY profile extruded along Z in [-1, 1])
    for i in range(n):
        j = (i + 1) % n
        f0, f1 = i, j
        b0, b1 = n + i, n + j
        faces.append([f0, b1, f1])
        faces.append([f0, b0, b1])

    cap_tris = [
        [0, 1, 4],
        [0, 4, 5],
        [1, 2, 3],
        [1, 3, 4],
        [0, 5, 7],
        [5, 6, 7],
    ]
    for tri in cap_tris:
        faces.append(tri)  # front +Z (CCW)
        faces.append([n + tri[0], n + tri[2], n + tri[1]])  # back -Z (CW -> outward)

    mesh = trimesh.Trimesh(vertices=vertices, faces=np.array(faces, dtype=np.int64), process=False)
    assert mesh.is_watertight
    assert mesh.volume > 0

    if not include_uvs:
        return mesh

    # Unwrap each face independently to a clean atlas grid so every triangle has non-overlapping UVs
    # (standard per-face/chart atlas for cube with groove: 4x4 tiles in [0, 1]^2)
    tri_mesh = mesh.subdivide() if False else mesh
    # Unweld per-face UVs (each triangle gets unique UV coords in its own chart tile)
    new_verts = []
    new_faces = []
    new_uvs = []
    n_tris = len(tri_mesh.faces)
    grid = int(np.ceil(np.sqrt(n_tris)))
    cell = 0.8 / grid
    margin = 0.1 / grid
    for tid, f in enumerate(tri_mesh.faces):
        gx = tid % grid
        gy = tid // grid
        u0 = gx * (1.0 / grid) + margin
        v0 = gy * (1.0 / grid) + margin
        v_coords = tri_mesh.vertices[f]
        # Map triangle onto right triangle inside [u0, u0+cell] x [v0, v0+cell]
        uvs = np.array([[u0, v0], [u0 + cell, v0], [u0, v0 + cell]], dtype=np.float64)
        base = len(new_verts)
        new_verts.extend(v_coords)
        new_faces.append([base, base + 1, base + 2])
        new_uvs.extend(uvs)

    uv_mesh = trimesh.Trimesh(
        vertices=np.array(new_verts, dtype=np.float64),
        faces=np.array(new_faces, dtype=np.int64),
        process=False,
    )
    uv_mesh.visual = trimesh.visual.TextureVisuals(uv=np.array(new_uvs, dtype=np.float64))
    return uv_mesh


def test_cube_with_groove_ao_and_curvature(tmp_path: Path):
    mesh = _make_cube_with_groove_mesh(include_uvs=True)
    mesh_path = tmp_path / "groove_cube.obj"
    mesh.export(mesh_path)

    res = bake_mesh_masks(
        mesh_path=mesh_path,
        resolution=128,
        padding_px=4,
        ao_samples=32,
    )
    assert res["ok"] is True, res["diagnostics"]
    assert res["data"]["has_uvs"] is True
    masks = res["data"]["masks"]
    for key in ("ao", "convex_curvature", "concave_curvature", "world_up", "height", "distance_to_edges", "cavity"):
        assert key in masks
        assert masks[key].shape == (128, 128)

    # Query per-point primitive evaluation on known regions of the cube-with-groove
    pts = res["data"]["sample_points"]
    ao = res["data"]["point_masks"]["ao"]
    conv = res["data"]["point_masks"]["convex_curvature"]
    conc = res["data"]["point_masks"]["concave_curvature"]
    wup = res["data"]["point_masks"]["world_up"]
    dist_e = res["data"]["point_masks"]["distance_to_edges"]

    # Groove floor center: x near 0, y near 0.4, z near 0
    groove_floor = (np.abs(pts[:, 0]) < 0.15) & (np.abs(pts[:, 1] - 0.4) < 0.05) & (np.abs(pts[:, 2]) < 0.5)
    # Outer flat face (+X face center: x near 1.0, |y| < 0.5, |z| < 0.5)
    flat_side = (pts[:, 0] > 0.95) & (np.abs(pts[:, 1]) < 0.4) & (np.abs(pts[:, 2]) < 0.4)
    # Outer flat top ledge: x in [0.5, 0.8], y near 1.0, |z| < 0.5
    flat_top = (pts[:, 0] > 0.45) & (pts[:, 0] < 0.85) & (pts[:, 1] > 0.95) & (np.abs(pts[:, 2]) < 0.5)
    # Outer convex edges (near x=1, y=1 or x=0.3, y=1)
    outer_edge = ((pts[:, 0] > 0.92) & (pts[:, 1] > 0.92))
    # Inner concave groove corners (near x=±0.3, y=0.4, away from front/back cap edges)
    groove_corner = (np.abs(np.abs(pts[:, 0]) - 0.3) < 0.08) & (np.abs(pts[:, 1] - 0.4) < 0.08) & (np.abs(pts[:, 2]) < 0.7)

    assert np.any(groove_floor) and np.any(flat_top) and np.any(flat_side)
    assert np.any(outer_edge) and np.any(groove_corner)

    assert float(np.mean(ao[groove_floor])) < float(np.mean(ao[flat_top])) - 0.15
    assert float(np.mean(ao[flat_side])) > 0.85
    assert float(np.mean(conv[flat_side])) < 0.05
    assert float(np.mean(conc[flat_side])) < 0.05
    assert float(np.mean(conv[outer_edge])) > 0.2
    assert float(np.mean(conc[outer_edge])) < 0.05
    assert float(np.mean(conc[groove_corner])) > 0.2
    assert float(np.mean(conv[groove_corner])) < 0.05
    assert float(np.mean(wup[flat_top])) > 0.95
    assert float(np.mean(wup[flat_side])) < 0.05
    assert float(np.mean(dist_e[outer_edge])) < float(np.mean(dist_e[flat_side]))


def test_mesh_without_uvs_triggers_triplanar_materialx_nodes(tmp_path: Path):
    mesh = _make_cube_with_groove_mesh(include_uvs=False)
    mesh_path = tmp_path / "no_uv_cube.obj"
    mesh.export(mesh_path)

    res = bake_mesh_masks(mesh_path=mesh_path, resolution=64)
    assert res["ok"] is True
    assert res["data"]["has_uvs"] is False
    assert res["data"]["masks"] == {}

    spec = {
        "schema_version": SCHEMA_VERSION,
        "name": "triplanar_mat",
        "physical_scale_m": 1.0,
        "parameters": {"has_uvs": False},
        "masks": {"up": {"primitive": "world_up"}},
        "layers": [
            {"source": "stone", "scale_m": 0.5, "mask": None},
            {"source": "moss", "scale_m": 0.5, "mask": {"primitive": "world_up"}},
        ],
        "sources": {},
        "last_judge_report": None,
    }
    xml = build_openpbr_mtlx(spec)
    assert "triplanarprojection" in xml
    assert "dotproduct" in xml
