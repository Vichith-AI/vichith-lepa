"""Tests for cross/parallel-polarised capture pipeline, CCM calibration, scale, and graph-cut tiling."""

import json
from pathlib import Path
import struct

import colour
import numpy as np
import OpenImageIO as oiio

from lepa.capture import process_capture
from lepa.io_utils import linear_to_srgb, srgb_to_linear
from lepa.ledger import load_ledger


def _write_bayer_dng(path: Path, linear_rgb: np.ndarray) -> None:
    """Write an uncompressed 16-bit RGGB Bayer DNG readable by rawpy."""
    rgb16 = np.round(np.clip(linear_rgb, 0.0, 1.0) * 65535.0).astype(np.uint16)
    h, w, _ = rgb16.shape
    bayer = np.zeros((h, w), dtype="<u2")
    bayer[0::2, 0::2] = rgb16[0::2, 0::2, 0]
    bayer[0::2, 1::2] = rgb16[0::2, 1::2, 1]
    bayer[1::2, 0::2] = rgb16[1::2, 0::2, 1]
    bayer[1::2, 1::2] = rgb16[1::2, 1::2, 2]
    pixels = bayer.tobytes()

    entries = [
        (254, 4, 1, 0),
        (256, 4, 1, w),
        (257, 4, 1, h),
        (258, 3, 1, 16),
        (259, 3, 1, 1),
        (262, 3, 1, 32803),
        (273, 4, 1, None),
        (277, 3, 1, 1),
        (278, 4, 1, h),
        (279, 4, 1, len(pixels)),
        (284, 3, 1, 1),
        (33421, 3, 2, struct.unpack("<I", struct.pack("<HH", 2, 2))[0]),
        (33422, 1, 4, struct.unpack("<I", bytes([0, 1, 1, 2]))[0]),
        (50706, 1, 4, struct.unpack("<I", bytes([1, 4, 0, 0]))[0]),
    ]
    ifd_off = 8
    pix_off = ifd_off + 2 + len(entries) * 12 + 4
    buf = bytearray(b"II" + struct.pack("<HI", 42, ifd_off) + struct.pack("<H", len(entries)))
    for tag, typ, count, val in entries:
        buf += struct.pack("<HHII", tag, typ, count, pix_off if tag == 273 else val)
    buf += struct.pack("<I", 0) + pixels
    path.write_bytes(bytes(buf))


def _write_srgb_jpeg(path: Path, linear_rgb: np.ndarray) -> None:
    srgb = np.round(np.clip(linear_to_srgb(linear_rgb), 0.0, 1.0) * 255.0).astype(np.uint8)
    h, w, c = srgb.shape
    spec = oiio.ImageSpec(w, h, c, oiio.UINT8)
    out = oiio.ImageOutput.create(str(path))
    assert out is not None
    out.open(str(path), spec)
    out.write_image(np.ascontiguousarray(srgb))
    out.close()


def _colorchecker24_linear_srgb() -> np.ndarray:
    cc = colour.CCS_COLOURCHECKERS["ColorChecker24 - After November 2014"]
    xyz = colour.xyY_to_XYZ(list(cc.data.values()))
    xyz_d65 = colour.chromatic_adaptation(
        xyz,
        colour.xy_to_XYZ(cc.illuminant),
        colour.xy_to_XYZ(colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["D65"]),
    )
    rgb = colour.XYZ_to_sRGB(xyz_d65, apply_cctf_encoding=False)
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def test_synthetic_truth_capture_delta_e_under_2(tmp_path: Path):
    """Render known material + synthetic ColorChecker24 under simulated camera matrix & polarised flash."""
    h, w = 256, 256
    # Ground-truth linear diffuse albedo with smooth procedural variation (tileable-ish region + chart area)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    true_albedo = np.zeros((h, w, 3), dtype=np.float32)
    true_albedo[:, :, 0] = 0.35 + 0.10 * np.sin(2.0 * np.pi * xx / 160.0) * np.cos(2.0 * np.pi * yy / 160.0)
    true_albedo[:, :, 1] = 0.25 + 0.07 * np.cos(2.0 * np.pi * xx / 160.0)
    true_albedo[:, :, 2] = 0.18 + 0.05 * np.sin(2.0 * np.pi * yy / 160.0)
    true_albedo = np.clip(true_albedo, 0.05, 0.85)

    # Known specular sheen added in parallel-polarised shot
    true_spec = (0.12 + 0.08 * np.sin(2.0 * np.pi * xx / 80.0)).astype(np.float32)

    # Render ColorChecker24 patches into top-left region [8:88, 8:128] (4 rows x 6 cols, 20x20 per patch)
    cc_ref = _colorchecker24_linear_srgb()
    cross_scene = true_albedo.copy()
    for idx in range(24):
        r = idx // 6
        c = idx % 6
        y0, y1 = 8 + r * 20, 8 + (r + 1) * 20
        x0, x1 = 8 + c * 20, 8 + (c + 1) * 20
        cross_scene[y0:y1, x0:x1, :] = cc_ref[idx]

    parallel_scene = cross_scene.copy()
    parallel_scene[100:, :, :] = np.clip(cross_scene[100:, :, :] + true_spec[100:, :, None], 0.0, 1.0)

    # Simulate realistic camera sensor colour matrix + warm flash gain (invertible 3x3)
    cam_from_srgb = np.array(
        [
            [0.82, 0.14, 0.04],
            [0.06, 0.78, 0.08],
            [0.02, 0.10, 0.72],
        ],
        dtype=np.float32,
    )
    cross_cam = np.clip(cross_scene @ cam_from_srgb, 0.0, 1.0)
    parallel_cam = np.clip(parallel_scene @ cam_from_srgb, 0.0, 1.0)

    cap_dir = tmp_path / "cap_synth"
    cap_dir.mkdir()
    _write_bayer_dng(cap_dir / "cross.dng", cross_cam)
    _write_bayer_dng(cap_dir / "parallel.dng", parallel_cam)

    # Material ROI is below the chart: [0, 112, 256, 144] -> tiled to 224x112
    capture_meta = {
        "id": "synth_plaster",
        "licence": "CC0-1.0",
        "ai_usage": "none",
        "url": "https://lepa.local/captures/synth_plaster",
        "cross": "cross.dng",
        "parallel": "parallel.dng",
        "chart": {
            "type": "colorchecker24",
            "corners": [[8, 8], [128, 8], [128, 88], [8, 88]],
        },
        "scale_reference": {
            "p1": [16, 240],
            "p2": [116, 240],
            "length_m": 0.5,
        },
        "roi": [0, 112, 256, 144],
        "overlap": 24,
    }
    (cap_dir / "capture.json").write_text(json.dumps(capture_meta), encoding="utf-8")

    out_dir = tmp_path / "cap_out"
    ledger_path = tmp_path / "ledger.json"
    res = process_capture(cap_dir, out_dir=out_dir, ledger_path=ledger_path)
    assert res["ok"] is True, res["diagnostics"]
    data = res["data"]
    assert abs(data["pixels_per_metre"] - 200.0) < 1e-3
    assert data["grade"] == "standard"

    # Verify recovered albedo against ground truth via CIE Delta E 2000 <= 2.0
    from lepa.io_utils import read_image_float
    untiled_srgb, _ = read_image_float(out_dir / "albedo_untiled.png")
    untiled_lin = srgb_to_linear(untiled_srgb)
    rec_lab = colour.XYZ_to_Lab(colour.sRGB_to_XYZ(untiled_lin, apply_cctf_decoding=False))
    gt_lab = colour.XYZ_to_Lab(colour.sRGB_to_XYZ(true_albedo[112:, :], apply_cctf_decoding=False))
    mean_de = float(np.mean(colour.delta_E(rec_lab, gt_lab, method="CIE 2000")))
    assert mean_de <= 2.0, f"Mean Delta E 2000 was {mean_de:.3f}"

    rec_srgb, _ = read_image_float(out_dir / "base_color.png")
    rec_lin = srgb_to_linear(rec_srgb)

    # Verify specular map captured non-zero specular energy
    spec_img, _ = read_image_float(out_dir / "specular_intensity.png")
    assert float(spec_img.mean()) > 0.05

    # Verify seamless borders (graph-cut seam optimisation)
    border_diff_x = float(np.mean(np.abs(rec_lin[:, 0, :] - rec_lin[:, -1, :])))
    border_diff_y = float(np.mean(np.abs(rec_lin[0, :, :] - rec_lin[-1, :, :])))
    assert border_diff_x < 0.02
    assert border_diff_y < 0.02

    # Verify ledger entry
    led = load_ledger(ledger_path)
    assert led["ok"] is True
    assert led["data"]["assets"]["synth_plaster"]["grade"] == "standard"


def test_jpeg_capture_refused_without_flag_and_marked_lower_grade_with_flag(tmp_path: Path):
    cap_dir = tmp_path / "cap_jpg"
    cap_dir.mkdir()
    img = np.full((128, 128, 3), 0.4, dtype=np.float32)
    _write_srgb_jpeg(cap_dir / "cross.jpg", img)
    _write_srgb_jpeg(cap_dir / "parallel.jpg", img + 0.05)

    meta = {
        "id": "phone_jpg_wall",
        "licence": "CC0-1.0",
        "ai_usage": "none",
        "cross": "cross.jpg",
        "parallel": "parallel.jpg",
        "grey_card": {"rect": [8, 8, 32, 32], "reflectance": 0.4},
        "scale_reference": {"p1": [0, 0], "p2": [100, 0], "length_m": 1.0},
    }
    (cap_dir / "capture.json").write_text(json.dumps(meta), encoding="utf-8")

    out_refused = tmp_path / "out_refused"
    ledger_path = tmp_path / "ledger.json"
    res_refused = process_capture(cap_dir, out_dir=out_refused, ledger_path=ledger_path, allow_jpeg=False)
    assert res_refused["ok"] is False
    assert any(d["code"] == "JPEG_INPUT_REFUSED" for d in res_refused["diagnostics"])
    assert not out_refused.exists()

    out_ok = tmp_path / "out_ok"
    res_ok = process_capture(cap_dir, out_dir=out_ok, ledger_path=ledger_path, allow_jpeg=True)
    assert res_ok["ok"] is True, res_ok["diagnostics"]
    assert res_ok["data"]["grade"] == "lower"
    led = load_ledger(ledger_path)
    assert led["data"]["assets"]["phone_jpg_wall"]["grade"] == "lower"
