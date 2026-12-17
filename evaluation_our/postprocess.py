"""GT evaluation and native Gaussian previews for our temporal RGB-D assets."""
import argparse
import csv
import fcntl
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
import trimesh
import yaml

from native_scene import NativeScene, ROOT, joint_transform
from preview import export_preview

sys.path.insert(0, str(ROOT / 'process-observatory'))
from experiment_manager import atomic_json, atomic_table, read_table


def line_distance(a, u, b, v):
    cross = np.cross(u, v)
    if np.linalg.norm(cross) < 1e-6:
        return float(np.linalg.norm(np.cross(b - a, u)))
    return float(abs(np.dot(cross, b - a)) / np.linalg.norm(cross))


@torch.no_grad()
def geometry_metrics(scene):
    from pytorch3d.loss import chamfer_distance

    meshes = [trimesh.load(scene.source / 'ground_truth' / name, force='mesh', process=False)
              for name in ('static.ply', 'dynamic.ply')]
    gt_kind = 'revolute' if scene.gt['type'] == 'rotate' else 'prismatic'
    gt_end = float(scene.preparation['relative_joint_range'])
    gt_transform = joint_transform(gt_kind, scene.gt['axis']['d'], np.asarray(scene.gt['axis']['o']), gt_end)
    states = []
    generator = torch.Generator(device=scene.device).manual_seed(0)
    for phase in (0., 1.):
        pred = scene.points_at(scene.end_value * phase)
        gt_points = [trimesh.sample.sample_surface(mesh, 10000, seed=17 + index)[0]
                     for index, mesh in enumerate(meshes)]
        if phase:
            gt_points[1] = gt_points[1] @ gt_transform[:3, :3].T + gt_transform[:3, 3]
        gt_tensors = [torch.tensor(p, dtype=torch.float32, device=scene.device) for p in gt_points]
        pred_sets = [pred[~scene.mobile], pred[scene.mobile], pred]
        static_count = round(10000 * meshes[0].area / (meshes[0].area + meshes[1].area))
        whole = torch.cat([gt_tensors[0][:static_count], gt_tensors[1][:10000 - static_count]])
        targets = [*gt_tensors, whole]
        values = []
        for predicted, target in zip(pred_sets, targets):
            if not len(predicted):
                values.append(None)
                continue
            predicted = predicted[torch.randperm(len(predicted), generator=generator, device=scene.device)[:10000]]
            target = target[torch.randperm(len(target), generator=generator, device=scene.device)[:10000]]
            values.append(float(chamfer_distance(predicted[None], target[None])[0]))
        states.append(values)
    metrics = {}
    for index, name in enumerate(('static', 'dynamic', 'whole')):
        metrics['avg_CD_' + name] = (states[0][index] + states[1][index]) / 2 if all(
            state[index] is not None for state in states) else None
    gt_axis = np.asarray(scene.gt['axis']['d'], dtype=float)
    gt_axis /= np.linalg.norm(gt_axis)
    metrics['avg_angle'] = float(np.degrees(np.arccos(np.clip(abs(np.dot(gt_axis, scene.axis)), 0, 1))))
    metrics['joint_type_error'] = int(gt_kind != scene.art['joint_type'])
    metrics['avg_distance'] = (10 * line_distance(np.asarray(scene.gt['axis']['o']), gt_axis,
        scene.origin, scene.axis)) if gt_kind == scene.art['joint_type'] == 'revolute' else None
    predicted_transform = joint_transform(scene.art['joint_type'], scene.axis, scene.origin, scene.end_value)
    error_rotation = predicted_transform[:3, :3] @ gt_transform[:3, :3].T
    rotation_error = float(np.degrees(np.arccos(np.clip((np.trace(error_rotation) - 1) / 2, -1, 1))))
    translation_error = float(np.linalg.norm(predicted_transform[:3, 3] - gt_transform[:3, 3]))
    metrics['avg_theta_diff'] = rotation_error if gt_kind == 'revolute' else translation_error
    metrics['endpoint_rotation_error_deg'] = rotation_error
    metrics['endpoint_translation_error'] = translation_error
    return metrics


@torch.no_grad()
def image_metrics(scene, directory):
    import piq

    perceptual = piq.LPIPS().to(scene.device).eval()
    cameras = np.load(scene.source / 'eval/camera_pose.npy')
    K = np.loadtxt(scene.source / 'eval/cam_K.txt')
    images = sorted((scene.source / 'eval/rgb').glob('*.png'))
    records = []
    render_dir = directory / 'renders'
    render_dir.mkdir(parents=True, exist_ok=True)
    for index, path in enumerate(images):
        target = np.array(Image.open(path).convert('RGB'), copy=True)
        height, width = target.shape[:2]
        predicted, _, _ = scene.render(cameras[index], [K[0, 0], K[1, 1], K[0, 2], K[1, 2]],
          [height, width], scene.value_at(scene.preparation['eval_original_indices'][index]), background='white')
        target = torch.tensor(target, device=scene.device, dtype=torch.float32).permute(2, 0, 1) / 255.
        values = dict(PSNR=float(-10 * torch.log10((predicted - target).square().mean().clamp_min(1e-10))),
                      SSIM=float(piq.ssim(predicted[None], target[None], data_range=1.)),
                      LPIPS=float(perceptual(predicted[None], target[None]).mean()))
        records.append(values)
        Image.fromarray((predicted.permute(1, 2, 0).cpu().numpy() * 255).astype('uint8')).save(render_dir / path.name)
    if not records:
        raise ValueError('No held-out observations for image evaluation')
    atomic_json(directory / 'image_metrics.json', dict(frames=records, count=len(records)))
    return {key: float(np.mean([record[key] for record in records])) for key in records[0]}


def publish_metrics(artifact, sample_id, values):
    # The old, already-running coordinator has no metric declaration. Support
    # backfills without touching its status/config or training process.
    run = next((parent for parent in artifact.parents if (parent / 'status.csv').exists()), None)
    if run is None:
        return
    with (run / '.freeartgs-metrics.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = run / 'metric.csv'
        rows = [row for row in read_table(path, ',') if row.get('sample_id') != sample_id]
        rows.append(dict(run_id=run.name, sample_id=sample_id, **{
            key: '' if value is None else value for key, value in values.items()}))
        fields = ['run_id', 'sample_id'] + sorted({key for row in rows for key in row} - {'run_id', 'sample_id'})
        atomic_table(path, rows, fields, ',')


def process(artifact, sample_id, frames=21, size=480):
    artifact = Path(artifact).resolve()
    config = yaml.safe_load((artifact / 'runtime/config.yaml').read_text())
    source = Path(config['runner']['source'])
    evaluation = artifact / 'evaluation'
    evaluation.mkdir(parents=True, exist_ok=True)
    scene = NativeScene(artifact, source)
    values = geometry_metrics(scene)
    values.update(image_metrics(scene, evaluation))
    protocol = dict(schema='freeartgs.our.evaluation.v1', sample_id=sample_id,
      alignment='single first corresponding camera; OpenCV to OpenGL conversion; no GT-axis fitting or ICP',
      align_transform=scene.align.tolist(), anchor_image_index=int(scene.indices[0]),
      geometry='Mean of start/end symmetric squared Chamfer: 10k Gaussian centers versus 10k GT surface samples, with whole-object GT samples allocated by surface area. Other methods may use extracted meshes.',
      axis_distance='10 x normalized length; undefined for prismatic joints, stored as null',
      state='Endpoint SE(3) error: rotation degrees for revolute GT; translation norm for prismatic GT. No subtraction of incompatible units.',
      appearance='Six held-out temporal observations, true camera poses, linearly interpolated predicted joint values; PIQ SSIM/LPIPS. No GT motion fitting.',
      predicted_type=scene.art['joint_type'], gt_type=scene.gt['type'],
      checkpoint=str(scene.checkpoint), checkpoint_step=scene.step,
      note='A wrong predicted joint type remains wrong in metrics and animations.',
      metric_values=values)
    atomic_json(evaluation / 'protocol.json', protocol)
    pred_revolute = scene.art['joint_type'] == 'revolute'
    state = float(np.degrees(scene.end_value)) if pred_revolute else scene.end_value
    atomic_json(evaluation / 'joint_info.json', [dict(id=0, joint='fixed'), dict(id=1,
      joint='hinge' if pred_revolute else 'slider', jointData=dict(state=state,
      axis=dict(origin=scene.origin.tolist() if pred_revolute else None, direction=scene.axis.tolist())))])
    atomic_json(evaluation / 'part_matching.json', dict(gt_to_pred_joint_idx=[0],
      protocol='one known articulated assembly; native moving-part classification, no GT relabeling'))
    fields = list(values)
    atomic_table(evaluation / 'result.csv', [{key: '' if value is None else value for key, value in values.items()}], fields, ',')
    publish_metrics(artifact, sample_id, values)
    export_preview(scene, ROOT / 'datasets/our/load' / sample_id, frames=frames, size=size)
    atomic_json(evaluation / 'complete.json', dict(complete=True, sample_id=sample_id,
      metrics=True, preview=True, checkpoint=str(scene.checkpoint)))
    summary_path = artifact / 'summary.json'
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    summary.update(evaluation='Our GT geometry, articulation and held-out RGB evaluation complete',
                   metrics='evaluation/result.csv', preview='visualization/articulation/comparison.gif',
                   metric_values=values)
    atomic_json(summary_path, summary)
    print('FREEARTGS_EVALUATION_AND_PREVIEW_COMPLETE', sample_id, json.dumps(values), flush=True)
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifact', type=Path, required=True)
    parser.add_argument('--sample-id', required=True)
    parser.add_argument('--frames', type=int, default=21)
    parser.add_argument('--size', type=int, default=480)
    args = parser.parse_args()
    torch.set_num_threads(4)
    with torch.inference_mode():
        process(args.artifact, args.sample_id, args.frames, args.size)


if __name__ == '__main__':
    main()
