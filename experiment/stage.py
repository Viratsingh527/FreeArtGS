"""Run native FreeArtGS stages with isolated data, config snapshots and timing."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

import yaml

from common import CONFIG_ROOT, REPO, STAGES, digest, select_samples, write_json


def validate_input(source, sample_id):
    import numpy as np
    from PIL import Image

    metadata = json.loads((source / 'preparation.json').read_text())
    validation = json.loads((source / 'validation.json').read_text())
    if not metadata['complete'] or not validation['complete'] or metadata['sample_id'] != sample_id:
        raise ValueError('The prepared input is incomplete or belongs to another sample')
    if metadata['fingerprint'] != validation['fingerprint']:
        raise ValueError('Input preparation and validation fingerprints differ')
    for path, expected in metadata['source_hashes'].items():
        if digest(path) != expected:
            raise ValueError('Source asset changed: ' + path)
    result = {}
    for split in ('train', 'eval'):
        directory = source if split == 'train' else source / 'eval'
        count = len(metadata[split + '_original_indices'])
        expected = {f'{i:05d}' for i in range(count)}
        for folder, suffix in [('rgb', '.png'), ('depth', '.npz'), ('masks', '.png')]:
            if {p.stem for p in (directory / folder).glob('*' + suffix)} != expected:
                raise ValueError(f'Incorrect frame set: {directory / folder}')
        K = np.loadtxt(directory / 'cam_K.txt')
        cameras = json.loads((directory / 'camera_params.json').read_text())
        if K.shape != (3, 3) or not np.isfinite(K).all() or len(cameras) != count or count < 1:
            raise ValueError('Invalid intrinsics or camera count')
        for name in sorted(expected):
            with Image.open(directory / 'rgb' / (name + '.png')) as image:
                image.load()
                if image.mode != 'RGB' or image.size != (metadata['size'], metadata['size']):
                    raise ValueError('Unexpected RGB format: ' + name)
            with Image.open(directory / 'masks' / (name + '.png')) as image:
                mask = np.asarray(image) > 127
            with np.load(directory / 'depth' / (name + '.npz')) as archive:
                depth = archive['depth']
            if (depth.shape != mask.shape or depth.dtype != np.float32 or not np.isfinite(depth).all()
                    or not mask.any() or (depth[mask] <= 0).any() or (depth[~mask] != 0).any()):
                raise ValueError('Invalid aligned depth/mask: ' + name)
        result[split] = count
    return dict(frames=result, size=metadata['size'], preparation_sha256=digest(source / 'preparation.json'),
                fingerprint=metadata['fingerprint'])


def require_files(base, names):
    for name in names:
        path = base / name
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError('Missing/empty native output: ' + str(path))


def validate_tracking(directory, expected_frames):
    covered = set()
    for window in sorted(directory.glob('window_*')):
        require_files(window, ['window_info.json', 'optimized_transformations.npz'])
        info = json.loads((window / 'window_info.json').read_text())
        indices = info['frame_indices']
        require_files(window, [f'seg_map_{i:05d}.npy' for i in range(len(indices))])
        covered.update(indices)
    missing = set(range(expected_frames)) - covered
    if missing:
        raise ValueError(f'Tracking is incomplete: {len(missing)} temporal frames lack segmentation')


def alias(path, target):
    if path.is_symlink():
        if path.resolve() != target.resolve():
            raise ValueError('Unexpected working directory link: ' + str(path))
    elif path.exists():
        raise ValueError('Expected a managed directory link: ' + str(path))
    else:
        path.symlink_to(os.path.relpath(target, path.parent), target_is_directory=True)


def prepare(args, row):
    source = Path(row['example_dir']).resolve()
    report = validate_input(source, args.sample_id)
    template = CONFIG_ROOT / (row['object_name'] + '.yaml')
    config = yaml.safe_load(template.read_text())
    profile = getattr(args, 'profile', 'upstream')
    if profile == 'fast':
        settings = json.loads((REPO / 'experiment/pipeline.json').read_text())['profiles']['fast']
        config['tracking'].update(settings['tracking'])
        for section, iterations in settings['iterations'].items():
            config[section]['max_num_iterations'] = iterations
    if config['paths']['object_name'] != row['object_name']:
        raise ValueError('Config object name differs from selected example')
    if config['split_eval']['enabled'] or not config['preprocess']['skip_segment']:
        raise ValueError('Prepared examples require split_eval.enabled=false and skip_segment=true')
    checkpoint = Path(config['preprocess']['feature_checkpoint_path'])
    if not checkpoint.is_absolute():
        checkpoint = REPO / checkpoint
    require_files(checkpoint.parent, [checkpoint.name])
    # Expose observations only to the native copier. Never stage GT part masks,
    # joint values, object poses or geometry as tracker/reconstruction inputs.
    input_dir = args.artifact / 'input' / row['object_name']
    for split in ('train', 'eval'):
        original = source if split == 'train' else source / 'eval'
        target = input_dir if split == 'train' else input_dir / 'eval'
        target.mkdir(parents=True, exist_ok=True)
        for name in ('rgb', 'depth', 'masks', 'cam_K.txt', 'camera_params.json'):
            link = target / name
            if link.is_symlink() and link.resolve() != (original / name).resolve():
                raise ValueError('Unexpected observation link: ' + str(link))
            if not link.exists():
                link.symlink_to(original / name, target_is_directory=(original / name).is_dir())
    config['paths'].update(original_data_dir=str(args.artifact / 'input'),
                           dataset_root=str(args.artifact / 'preprocessed'),
                           output_root=str(args.artifact / 'reconstruction'))
    for section in ('train_parts', 'twopart_blend', 'splatfacto_art'):
        config[section]['seed'] = args.seed
    config['runner'] = dict(sample_id=args.sample_id, seed=args.seed, source=str(source), profile=profile,
                            template_sha256=digest(template), **report)
    config_path = args.artifact / 'runtime/config.yaml'
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    (config_path.parent / 'config.sha256').write_text(digest(config_path) + '\n')
    # Create real targets before exposing links. Nerfstudio creates children
    # through model/, and pathlib cannot mkdir through a dangling parent link.
    (args.artifact / 'preprocessed' / row['object_name']).mkdir(parents=True, exist_ok=True)
    (args.artifact / 'reconstruction' / row['object_name']).mkdir(parents=True, exist_ok=True)
    alias(args.artifact / 'data', args.artifact / 'preprocessed' / row['object_name'])
    alias(args.artifact / 'model', args.artifact / 'reconstruction' / row['object_name'])
    write_json(args.artifact / 'runtime/input_validation.json', report)
    return config


def load_runtime(args, row):
    path = args.artifact / 'runtime/config.yaml'
    if digest(path) != (path.parent / 'config.sha256').read_text().strip():
        raise ValueError('Runtime config was modified after prepare; choose a fresh run')
    config = yaml.safe_load(path.read_text())
    recorded = config['runner']
    if recorded['seed'] != args.seed or recorded['sample_id'] != args.sample_id:
        raise ValueError('Run identity differs from prepared config; choose a fresh run')
    if recorded.get('profile', 'upstream') != getattr(args, 'profile', 'upstream'):
        raise ValueError('Profile changed after prepare; choose a fresh run')
    template = CONFIG_ROOT / (row['object_name'] + '.yaml')
    source = Path(row['example_dir']).resolve()
    if recorded['template_sha256'] != digest(template):
        raise ValueError('Sample config changed after prepare; choose a fresh run')
    if recorded['preparation_sha256'] != digest(source / 'preparation.json'):
        raise ValueError('Prepared observations changed after this run was created')
    alias(args.artifact / 'data', args.artifact / 'preprocessed' / row['object_name'])
    alias(args.artifact / 'model', args.artifact / 'reconstruction' / row['object_name'])
    return config


class NativeRunner:
    def __init__(self, args, config):
        self.args, self.config = args, config
        self.config_path = args.artifact / 'runtime/config.yaml'
        self.data = args.artifact / 'data'
        self.model = args.artifact / 'model'
        self.timings = []
        self.env = {**os.environ, 'FREEARTGS_SEED': str(args.seed), 'PYTHONHASHSEED': str(args.seed)}

    def run(self, command):
        command = list(map(str, command))
        print('Command:', shlex.join(command), flush=True)
        start = time.monotonic()
        result = subprocess.run(command, cwd=REPO, env=self.env)
        self.timings.append(dict(command=command, seconds=time.monotonic() - start, exit_code=result.returncode))
        if result.returncode:
            raise subprocess.CalledProcessError(result.returncode, command)

    def script(self, name, *arguments):
        self.run([sys.executable, REPO / 'experiment/seeded_exec.py', REPO / name, *arguments])

    def configured(self, name, *arguments):
        self.script(name, '--config', self.config_path, *arguments)

    def train(self, method, section, output, model_flags, parser, data_flags, extra=()):
        settings = self.config[section]
        command = [Path(sys.executable).parent / 'ns-train', method, '--data', self.data,
                   '--output-dir', output, '--experiment-name', output.name,
                   '--specialize-output-dir', 'True', '--vis', settings['vis'],
                   '--machine.seed', self.args.seed, '--max-num-iterations', settings['max_num_iterations']]
        for key, flag in model_flags.items():
            command += ['--pipeline.model.' + flag, settings[key]]
        if self.config.get('runner', {}).get('profile') == 'fast':
            from nerfstudio.configs.method_configs import method_configs
            budget = settings['max_num_iterations']
            command += ['--steps-per-eval-image', 1000, '--steps-per-eval-all-images', 0,
                        '--pipeline.model.stop-split-at', max(500, budget // 2)]
            for name, group in method_configs[method].optimizers.items():
                if hasattr(group.get('scheduler'), 'max_steps'):
                    command += [f'--optimizers.{name}.scheduler.max-steps', budget]
        scale = settings['penalty_scale']
        command += ['--pipeline.model.camera-optimizer.trans-l2-penalty', scale * settings['trans_penalty_factor'],
                    '--pipeline.model.camera-optimizer.rot-l2-penalty', scale * settings['rot_penalty_factor'],
                    *extra, parser, *data_flags]
        self.run(command)
        checkpoint = output / 'nerfstudio_models' / f"step-{settings['max_num_iterations'] - 1:09d}.ckpt"
        require_files(output, ['config.yml', str(checkpoint.relative_to(output))])
        alias(output / 'runner_checkpoint.ckpt', checkpoint)

    def export(self, output, articulation=False):
        for kind in ('gaussian-splat', 'cameras') + (('articulation',) if articulation else ()):
            command = [Path(sys.executable).parent / 'ns-export', kind, '--load-config', output / 'config.yml',
                       '--output-dir', output, '--world-frame', 'True']
            if kind == 'cameras':
                command += ['--optimized', 'True']
            self.run(command)
        names = ['object_3dgs.ply', 'transforms_train.json', 'transforms_eval.json']
        if articulation:
            names += ['articulation.json', '3dgs_part_weight.txt']
        require_files(output, names)

    def moving_part(self):
        part = (self.model / 'motion_part.txt').read_text().strip()
        if part not in ('0', '1'):
            raise ValueError('Native moving-part selection must be 0 or 1')
        return part

    def execute(self):
        import numpy as np
        stage = self.args.stage
        shared_flags = dict(fg_mask_lambda='fg-mask-lambda', sensor_depth_lambda='sensor-depth-lambda',
                            sh_degree='sh-degree')
        if stage == 'preprocess':
            self.run(['bash', REPO / 'pipelines/preprocess.sh', '--config', self.config_path])
            count = self.config['runner']['frames']['train']
            for folder, suffix in [('images', '.png'), ('point_clouds', '.ply'), ('features', '.npz')]:
                require_files(self.data / folder, [f'{i:05d}{suffix}' for i in range(count)])
            for file in sorted((self.data / 'features').glob('*.npz')):
                with np.load(file) as archive:
                    feature = archive['feat']
                    if feature.shape[0] != 1024 or not np.isfinite(feature).all():
                        raise ValueError('Invalid DINO features: ' + str(file))
            for name in ('ground_truth', 'rendered_masks', 'joint_states.json', 'object_poses.json'):
                if (self.data / name).exists():
                    raise ValueError('Ground-truth annotations entered the working training data: ' + name)
        elif stage == 'tracking':
            self.configured('estimotion_2part/track_2part.py')
            self.configured('estimotion_2part/utils/segmap_video.py')
            maps = list((self.data / 'tracking').glob('window_*/seg_map_*.npy'))
            if not maps:
                raise ValueError('Tracking produced no segmentation maps')
            frames = self.config['runner']['frames']['train']
            if not self.config['tracking'].get('no_pingpong', False):
                frames = 2 * frames - (0 if self.config['tracking'].get('include_turn_frame', False) else 1)
            validate_tracking(self.data / 'tracking', frames)
        elif stage == 'icp':
            arguments = ['--data_dir', self.data, '--skip_smooth']
            if self.config['tracking'].get('no_pingpong', False):
                arguments += ['--no_pingpong']
            self.script('preprocessing/bundle_preprocess.py', *arguments)
            for part in (0, 1):
                require_files(self.data / f'mask_{part}',
                              [f'{i:05d}.png' for i in range(self.config['runner']['frames']['train'])])
            self.configured('icp/generate_pcd.py')
            self.configured('icp/color_icp_gpu.py')
            for part in (0, 1):
                require_files(self.data, [f'transforms_{part}.json', f'global_poses_{part}.npy'])
                poses = json.loads((self.data / f'transforms_{part}.json').read_text())['frames']
                if len(poses) < 2 or not all(np.isfinite(frame['transform_matrix']).all() for frame in poses):
                    raise ValueError('ICP produced insufficient/nonfinite poses')
        elif stage == 'parts':
            self.configured('reconstruction/generate_ply.py')
            section = self.config['train_parts']
            for part in (0, 1):
                output = self.model / f'part_{part}'
                self.train('splatfacto-depth', 'train_parts', output, shared_flags, 'part-data',
                           ['--part_id', part], ['--enable-frame-filtering', section['enable_frame_filtering']])
                self.export(output)
            self.configured('preprocessing/compare_cam_motion.py')
            self.moving_part()
        elif stage == 'blend':
            section = self.config['twopart_blend']
            flags = {**shared_flags, **{key: key.replace('_', '-') for key in
                     ('obj_pose_opt_enabled', 'trainable_weights', 'enable_gs_refinement',
                      'obj_trans_l2_penalty', 'obj_rot_l2_penalty')}}
            flags['camera_optimizer_mode'] = 'camera-optimizer.mode'
            output = self.model / 'twopart_blend'
            self.train('twopart-blend', 'twopart_blend', output, flags, 'twopart-blend-data',
                       ['--data', self.data, '--part0_dir', self.model / 'part_0', '--part1_dir', self.model / 'part_1',
                        '--output-dir', output, '--motion_part', self.moving_part()],
                       ['--enable-frame-filtering', section['enable_frame_filtering']])
            self.export(output)
            require_files(output, ['object_poses_train.json'])
        elif stage == 'train':
            self.configured('preprocessing/estimate_joint.py')
            flags = {**shared_flags, **{key: key.replace('_', '-') for key in
                     ('optimize_joint_axis', 'optimize_joint_origin', 'optimize_joint_params',
                      'origin_adjustment_weight', 'axis_adjustment_weight')}}
            flags['enable_refine'] = 'enable-gs-refinement'
            output = self.model / 'splatfacto-art'
            self.train('splatfacto-art', 'splatfacto_art', output, flags, 'splatfacto-art-data',
                       ['--twopart-blend-dir', self.model / 'twopart_blend', '--motion_part', self.moving_part(),
                        '--data-dir', self.data, '--output-dir', output])
        elif stage == 'export':
            output = self.model / 'splatfacto-art'
            self.export(output, articulation=True)
            self.validate_final(output)
            self.script('evaluation_our/postprocess.py', '--artifact', self.args.artifact,
                        '--sample-id', self.args.sample_id)

    def validate_final(self, output):
        import numpy as np
        from plyfile import PlyData

        points = PlyData.read(output / 'object_3dgs.ply')['vertex'].data
        if len(points) < 1 or not all(np.isfinite(points[name]).all() for name in points.dtype.names):
            raise ValueError('Final Gaussian PLY is empty or nonfinite')
        weights = np.loadtxt(output / '3dgs_part_weight.txt')
        if weights.size != len(points) or not np.isfinite(weights).all():
            raise ValueError('Final part weights differ from Gaussian count or are nonfinite')
        articulation = json.loads((output / 'articulation.json').read_text())
        axis = np.asarray(articulation['joint_axis_world'])
        origin = np.asarray(articulation['joint_origin_world'])
        if (articulation['joint_type'] not in ('revolute', 'prismatic') or axis.shape != (3,)
                or origin.shape != (3,) or not np.isfinite(axis).all() or not np.isfinite(origin).all()
                or np.linalg.norm(axis) < 1e-6 or not articulation['frames']):
            raise ValueError('Final articulation is invalid')
        value_key = 'angle_rad' if articulation['joint_type'] == 'revolute' else 'distance'
        if not all(np.isfinite(frame[value_key]) for frame in articulation['frames']):
            raise ValueError('Nonfinite predicted articulation values')
        for split in ('train', 'eval'):
            cameras = json.loads((output / f'transforms_{split}.json').read_text())
            if not cameras or not all(np.isfinite(frame['transform']).all() for frame in cameras):
                raise ValueError('Missing/nonfinite final camera poses')
        write_json(self.args.artifact / 'summary.json', dict(sample_id=self.args.sample_id,
                   model=str(output), gaussian_count=len(points), motion_part=int(self.moving_part()),
                   joint_type=articulation['joint_type'], axis=axis.tolist(), origin=origin.tolist(),
                   articulation_frames=len(articulation['frames']), exports_validated=True,
                   evaluation='Our-dataset evaluation and native GIF generation follow export validation',
                   runtime_config=str(self.config_path)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample-id', required=True)
    parser.add_argument('--artifact', type=Path, required=True)
    parser.add_argument('--stage', choices=STAGES, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--dataset', choices=['our'], default='our')
    parser.add_argument('--profile', choices=['upstream', 'fast'], default='upstream')
    args = parser.parse_args()
    args.artifact = args.artifact.resolve()
    row = select_samples(args.sample_id)[0]
    args.artifact.mkdir(parents=True, exist_ok=True)
    report_path = args.artifact / 'stage_reports' / (args.stage + '.json')
    report_path.unlink(missing_ok=True)
    started = dt.datetime.now(dt.timezone.utc).isoformat()
    begin = time.monotonic()
    runner = None
    try:
        config = prepare(args, row) if args.stage == 'prepare' else load_runtime(args, row)
        runner = NativeRunner(args, config)
        if args.stage != 'prepare':
            runner.execute()
        write_json(report_path, dict(stage=args.stage, sample_id=args.sample_id, started_at=started,
                   seconds=time.monotonic() - begin, completed=True, commands=runner.timings))
        print('@experiment ' + json.dumps(dict(current=1, total=1, unit='stage')), flush=True)
    except BaseException as error:
        write_json(report_path.with_suffix('.failed.json'), dict(stage=args.stage, started_at=started,
                   seconds=time.monotonic() - begin, completed=False, error=str(error),
                   commands=runner.timings if runner else []))
        raise


if __name__ == '__main__':
    main()
