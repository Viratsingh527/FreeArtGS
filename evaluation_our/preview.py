"""Render annotated GT meshes and the native saved articulated Gaussian model."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import tempfile
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import trimesh

from native_scene import ROOT
from articulation import FILES, PREVIEW_DIRECTORY, SCHEMA
from articulation_renderer import choose_camera, motion_matrix
from axis_geometry_3d import build_axis_meshes, compose_axis_depth


def rasterize(meshes, w2c, focal, size, device):
    from pytorch3d.structures import Meshes
    from pytorch3d.renderer.mesh.rasterize_meshes import rasterize_meshes

    vertices, faces, colors = [], [], []
    offset = 0
    for mesh, color in meshes:
        v = np.asarray(mesh.vertices)
        camera = v @ w2c[:3, :3].T + w2c[:3, 3]
        u = camera[:, 0] / camera[:, 2] * focal + size / 2
        y = camera[:, 1] / camera[:, 2] * focal + size / 2
        ndc = np.stack([1 - 2 * u / (size - 1), 1 - 2 * y / (size - 1), camera[:, 2]], -1)
        vertices.append(torch.tensor(ndc, device=device, dtype=torch.float32))
        faces.append(torch.tensor(np.asarray(mesh.faces) + offset, device=device, dtype=torch.int64))
        shade = .45 + .55 * np.abs(np.asarray(mesh.vertex_normals) @ (-w2c[2, :3]))
        base = np.asarray(mesh.visual.vertex_colors)[:, :3] / 255. if color is None else np.asarray(color)[None]
        colors.append(torch.tensor(base * shade[:, None], device=device, dtype=torch.float32))
        offset += len(v)
    mesh = Meshes(verts=[torch.cat(vertices)], faces=[torch.cat(faces)])
    face_ids, z, bary, _ = rasterize_meshes(mesh, image_size=size, faces_per_pixel=1,
                 perspective_correct=True, cull_backfaces=False, bin_size=64,
                 max_faces_per_bin=len(mesh.faces_packed()))
    ids = face_ids[0, :, :, 0]
    valid = ids >= 0
    attributes = torch.cat(colors)[mesh.faces_packed()]
    rgb = (attributes[ids.clamp(min=0)] * bary[0, :, :, 0, :, None]).sum(-2)
    rgb[~valid] = 0
    return rgb.permute(2, 0, 1).clamp(0, 1), z[0, :, :, 0], valid


@torch.no_grad()
def export_preview(scene, sample_path, frames=21, size=480):
    meshes = [trimesh.load(scene.source / 'ground_truth' / name, force='mesh', process=False)
              for name in ('static.ply', 'dynamic.ply')]
    gt = scene.gt
    _, w2c, focal = choose_camera(sample_path, meshes, [gt], size)
    span = float(np.ptp(np.concatenate([m.vertices for m in meshes]), axis=0).max())
    end = meshes[1].copy()
    end.apply_transform(motion_matrix(gt, 1))
    points = scene.points_at(0).cpu().numpy()
    moving = points[scene.mobile.cpu().numpy()]
    pred_origin = scene.origin if scene.art['joint_type'] == 'revolute' else (
        moving.mean(0) if len(moving) else points.mean(0))
    bounds = np.concatenate([meshes[0].vertices, meshes[1].vertices, end.vertices, points])
    # Prismatic pivots are undefined; its glyph runs through the inferred mobile centroid.
    gt_axes, gt_records = build_axis_meshes([dict(type=gt['type'], origin=gt['axis']['o'],
        direction=gt['axis']['d'], center=meshes[1].vertices.mean(0))], bounds, span)
    pred_axes, pred_records = build_axis_meshes([dict(type='rotate' if scene.art['joint_type'] == 'revolute' else 'translate',
        origin=pred_origin, direction=scene.axis, center=pred_origin,
        anchor_policy='predicted hinge line' if scene.art['joint_type'] == 'revolute' else 'mobile centroid; prismatic pivot undefined')], bounds, span)
    fit = np.concatenate([bounds, *[mesh.vertices for mesh in [*gt_axes, *pred_axes]]])
    camera_points = fit @ w2c[:3, :3].T + w2c[:3, 3]
    if camera_points[:, 2].min() < .2:
        w2c[2, 3] += .2 - camera_points[:, 2].min()
        camera_points = fit @ w2c[:3, :3].T + w2c[:3, 3]
    projected = camera_points[:, :2] / camera_points[:, 2:3]
    focal = min(focal, (size / 2 - 16) / max(np.abs(projected[:, 0]).max(), 1e-6),
                (size / 2 - 65) / max(np.abs(projected[:, 1]).max(), 1e-6)) * .98
    c2w_gl = np.linalg.inv(w2c) @ np.diag([1., -1., -1., 1.])
    axis_rgb, axis_depth, axis_mask = rasterize([(m, None) for m in pred_axes], w2c, focal, size, scene.device)
    font_path = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    font = ImageFont.truetype(font_path, 13) if Path(font_path).exists() else ImageFont.load_default()
    gt_range = gt[gt['type']]['r'] - gt[gt['type']]['l']
    pred_range = np.degrees(scene.end_value) if scene.art['joint_type'] == 'revolute' else scene.end_value
    gt_label = f"{gt['type']} {gt_range:.3f} {'deg' if gt['type'] == 'rotate' else 'units'}"
    pred_label = f"{scene.art['joint_type']} {pred_range:.3f} {'deg' if scene.art['joint_type'] == 'revolute' else 'units'}"
    sequences = dict(ground_truth=[], prediction=[], comparison=[])

    def decorate(tensor, title, label, phase):
        image = Image.fromarray((tensor.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype('uint8'))
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, size, 46), fill='#0d2229')
        draw.text((10, 6), title, font=font, fill='white')
        draw.text((10, 26), label, font=font, fill='#8fe4d0')
        draw.rectangle((0, size - 25, size, size), fill='#0d2229')
        draw.text((10, size - 21), f'Articulation {phase:.0%} | 3D axis, shared camera', font=font, fill='white')
        return image

    for phase in np.linspace(0, 1, frames):
        dynamic = meshes[1].copy()
        dynamic.apply_transform(motion_matrix(gt, float(phase)))
        rgb_gt, _, _ = rasterize([(meshes[0], [.55, .65, .69]), (dynamic, [.96, .53, .20]),
                                  *[(m, None) for m in gt_axes]], w2c, focal, size, scene.device)
        rgb, depth, alpha = scene.render(c2w_gl, [focal, focal, size / 2, size / 2],
                                         [size, size], scene.end_value * phase, background='black')
        rgb = compose_axis_depth(rgb, depth, alpha, axis_rgb, axis_depth, axis_mask,
                                 torch.zeros(3, device=scene.device))
        left = decorate(rgb_gt, 'Ground truth / mesh', gt_label, phase)
        right = decorate(rgb, 'Prediction / native final Gaussians', pred_label, phase)
        pair = Image.new('RGB', (size * 2 + 2, size), '#42616a')
        pair.paste(left, (0, 0)); pair.paste(right, (size + 2, 0))
        sequences['ground_truth'].append(left); sequences['prediction'].append(right)
        sequences['comparison'].append(pair)
    directory = scene.artifact / PREVIEW_DIRECTORY
    directory.mkdir(parents=True, exist_ok=True)
    paths = [scene.checkpoint, scene.output / 'articulation.json', scene.source / 'ground_truth/joint.json',
             Path(__file__), Path(__file__).with_name('native_scene.py')]
    fingerprint = hashlib.sha256(json.dumps([[str(p), p.stat().st_size, p.stat().st_mtime_ns]
                                             for p in paths]).encode()).hexdigest()
    with tempfile.TemporaryDirectory(prefix='.preview-', dir=directory) as temporary:
        temporary = Path(temporary)
        for key, images in sequences.items():
            loop = images + images[-2:0:-1]
            durations = [80] * len(loop)
            durations[0] = durations[frames - 1] = 480
            loop[0].save(temporary / FILES[key], save_all=True, append_images=loop[1:],
                         duration=durations, loop=0, disposal=2, optimize=False)
        sequences['comparison'][0].save(temporary / FILES['poster'])
        metadata = dict(schema=SCHEMA, complete=True, fingerprint=fingerprint,
          frame_count=len(loop), duration_ms=sum(durations), panel_size=size,
          ground_truth_label=gt_label, prediction_label=pred_label,
          renderer='native FreeArtGS checkpoint renderer with continuous part opacity weights',
          created_at=dt.datetime.now(dt.timezone.utc).isoformat(), ground_truth_axes=gt_records,
          predicted_axes=pred_records, camera_world_to_view=w2c.tolist(),
          interpolation='GT annotation and independent predicted temporal endpoint; no GT joint-type correction',
          axis_rendering='world-space triangle glyphs, depth-tested against native Gaussian surface depth')
        (temporary / 'preview.json').write_text(json.dumps(metadata, indent=2) + '\n')
        for name in [*FILES.values(), 'preview.json']:
            os.replace(temporary / name, directory / name)
    from articulation_export import validate_export
    validate_export(scene.artifact)
    print('FREEARTGS_PREVIEW_VALIDATED', scene.artifact, flush=True)
