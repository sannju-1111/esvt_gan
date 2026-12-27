"""Surface extraction, smoothing, mesh validation and export (manuscript Sections 6.1, 6.5 and 8.6)."""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from skimage import measure


def mask_to_mesh(volume: np.ndarray, level: float = 0.5, spacing=(1.0, 1.0, 1.0)):
    """Marching Cubes on a binary mask or probability map. Returns (verts in mm, faces)."""
    v = np.pad(np.asarray(volume, dtype=np.float32), 1)
    if v.max() < level:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=int)
    verts, faces, _, _ = measure.marching_cubes(v, level=level)
    return (verts - 1.0) * np.asarray(spacing), faces


def _adjacency(n_verts: int, faces: np.ndarray) -> sparse.csr_matrix:
    i = faces[:, [0, 1, 2, 1, 2, 0]].ravel()
    j = faces[:, [1, 2, 0, 0, 1, 2]].ravel()
    a = sparse.coo_matrix((np.ones_like(i, dtype=float), (i, j)), shape=(n_verts, n_verts)).tocsr()
    a.data[:] = 1.0
    deg = np.asarray(a.sum(axis=1)).ravel()
    deg[deg == 0] = 1.0
    return sparse.diags(1.0 / deg) @ a  # row-normalised: uniform weights w_ij = 1/|N(i)|


def laplacian_smooth(verts: np.ndarray, faces: np.ndarray, iterations: int = 10, mu: float = 0.5) -> np.ndarray:
    """v ← v + μ Σ_j w_ij (v_j − v), uniform weights (manuscript Eq. for Laplacian smoothing)."""
    w = _adjacency(len(verts), faces)
    v = verts.astype(float).copy()
    for _ in range(iterations):
        v = v + mu * (w @ v - v)
    return v


def taubin_smooth(verts: np.ndarray, faces: np.ndarray, iterations: int = 10, lam: float = 0.5,
                  mu: float = -0.53) -> np.ndarray:
    """Taubin λ|μ smoothing: alternating shrink and inflate steps, which limits volume loss."""
    w = _adjacency(len(verts), faces)
    v = verts.astype(float).copy()
    for _ in range(iterations):
        v = v + lam * (w @ v - v)
        v = v + mu * (w @ v - v)
    return v


def mesh_volume_ml(verts: np.ndarray, faces: np.ndarray) -> float:
    """Enclosed volume (mL = cm³) of a closed triangle mesh with vertices in mm."""
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    return float(abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0 / 1000.0)


def mesh_surface_distances(verts_a: np.ndarray, verts_b: np.ndarray) -> dict[str, float]:
    """Symmetric vertex-to-vertex surface distances between two meshes (mm)."""
    d_ab, _ = cKDTree(verts_b).query(verts_a)
    d_ba, _ = cKDTree(verts_a).query(verts_b)
    both = np.concatenate([d_ab, d_ba])
    return {"assd": float(both.mean()), "hd95": float(max(np.percentile(d_ab, 95), np.percentile(d_ba, 95))),
            "max": float(both.max())}


def smoothing_effect(mask: np.ndarray, spacing=(1.0, 1.0, 1.0), method: str = "laplacian",
                     iterations: int = 10, **kwargs) -> dict[str, float]:
    """Volume change and vertex displacement caused by smoothing one mask's mesh."""
    verts, faces = mask_to_mesh(mask, 0.5, spacing)
    smooth = (laplacian_smooth if method == "laplacian" else taubin_smooth)(verts, faces, iterations, **kwargs)
    v0, v1 = mesh_volume_ml(verts, faces), mesh_volume_ml(smooth, faces)
    disp = np.linalg.norm(smooth - verts, axis=1)
    return {"volume_raw_ml": v0, "volume_smoothed_ml": v1, "volume_change_pct": 100.0 * (v1 - v0) / v0,
            "mean_displacement_mm": float(disp.mean()), "p95_displacement_mm": float(np.percentile(disp, 95))}


def save_stl(path, verts: np.ndarray, faces: np.ndarray, name: str = "tumour") -> Path:
    """Binary STL (for 3D printing and most planning software)."""
    path = Path(path)
    tri = verts[faces].astype(np.float32)
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    norm = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, norm, out=np.zeros_like(normals), where=norm > 0).astype(np.float32)
    with open(path, "wb") as fh:
        fh.write(name.encode("ascii", "replace")[:80].ljust(80, b" "))
        fh.write(struct.pack("<I", len(faces)))
        rec = np.zeros(len(faces), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
        rec["n"], rec["v"] = normals, tri
        fh.write(rec.tobytes())
    return path


def save_obj(path, verts: np.ndarray, faces: np.ndarray, vertex_values: np.ndarray | None = None) -> Path:
    """Wavefront OBJ. ``vertex_values`` (e.g. margin in mm) is written as a comment per vertex so it
    survives in the file; map it to colour in the viewer of your choice."""
    path = Path(path)
    with open(path, "w", encoding="ascii") as fh:
        for i, v in enumerate(verts):
            fh.write(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n")
            if vertex_values is not None:
                fh.write(f"# value {vertex_values[i]:.4f}\n")
        for f in faces + 1:
            fh.write(f"f {f[0]} {f[1]} {f[2]}\n")
    return path
