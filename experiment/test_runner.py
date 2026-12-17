"""Focused runner checks; no training, model loading or source-data writes."""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import yaml

from common import CONFIG_ROOT, digest, select_samples
from stage import NativeRunner, load_runtime, prepare, validate_tracking


class RunnerTests(unittest.TestCase):
    def test_selection_has_eleven_assets_and_one_bus(self):
        rows = select_samples()
        self.assertEqual(len(rows), 11)
        self.assertEqual([r['object_name'] for r in rows if r['sample_id'].startswith('bus/')], ['city_bus_0002'])
        self.assertEqual(len(select_samples('city_bus_0002,bus/city_bus_0002')), 1)
        with self.assertRaises(ValueError):
            select_samples('city_bus_0001')

    def test_prepare_stages_only_observations_and_rejects_config_edits(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'source'
            source.mkdir()
            (source / 'preparation.json').write_text('{}')
            for directory in (source, source / 'eval'):
                directory.mkdir(exist_ok=True)
                for name in ('rgb', 'masks', 'depth'):
                    (directory / name).mkdir()
                for name in ('cam_K.txt', 'camera_params.json'):
                    (directory / name).write_text('[]')
            config_dir = root / 'configs'
            config_dir.mkdir()
            name = 'city_bus_0002'
            template = config_dir / (name + '.yaml')
            template.write_text((CONFIG_ROOT / template.name).read_text())
            row = dict(object_name=name, example_dir=str(source))
            args = argparse.Namespace(artifact=root / 'artifact', sample_id='bus/' + name, seed=7)
            args.artifact.mkdir()
            report = dict(frames=dict(train=2, eval=1), size=640, fingerprint='fixture',
                          preparation_sha256=digest(source / 'preparation.json'))
            with patch('stage.validate_input', return_value=report), patch('stage.CONFIG_ROOT', config_dir):
                config = prepare(args, row)
                self.assertTrue((args.artifact / 'data').is_dir())
                self.assertTrue((args.artifact / 'model').is_dir())
                (args.artifact / 'model/part_0').mkdir()
                self.assertEqual(set((args.artifact / 'input' / name).iterdir()),
                                 {args.artifact / 'input' / name / n for n in
                                  ('rgb', 'masks', 'depth', 'cam_K.txt', 'camera_params.json', 'eval')})
                for section in ('train_parts', 'twopart_blend', 'splatfacto_art'):
                    self.assertEqual(config[section]['seed'], 7)
                    self.assertEqual(config[section]['max_num_iterations'], 30000)
                self.assertEqual(load_runtime(args, row), config)
                template.write_text(template.read_text() + '\n# changed\n')
                with self.assertRaisesRegex(ValueError, 'Sample config changed'):
                    load_runtime(args, row)
                template.write_text((CONFIG_ROOT / template.name).read_text())
                path = args.artifact / 'runtime/config.yaml'
                path.write_text(path.read_text() + '\n# changed\n')
                with self.assertRaisesRegex(ValueError, 'Runtime config was modified'):
                    load_runtime(args, row)

    def test_native_commands_parse_with_real_custom_nerfstudio(self):
        import tyro
        from nerfstudio.scripts.train import AnnotatedBaseConfigUnion

        config = yaml.safe_load((CONFIG_ROOT / 'city_bus_0002.yaml').read_text())
        config['runner'] = dict(frames=dict(train=114, eval=6))
        for section in ('train_parts', 'twopart_blend', 'splatfacto_art'):
            config[section]['max_num_iterations'] = 2
        with tempfile.TemporaryDirectory() as temporary:
            artifact = Path(temporary)
            for part in (0, 1):
                output = artifact / 'model' / f'part_{part}'
                output.mkdir(parents=True)
                (output / 'config.yml').write_text('fixture')
                checkpoint = output / 'nerfstudio_models/step-000000001.ckpt'
                checkpoint.parent.mkdir()
                checkpoint.write_text('fixture')
            (artifact / 'model/motion_part.txt').write_text('1')
            output = artifact / 'model/twopart_blend'
            output.mkdir()
            (output / 'object_poses_train.json').write_text('[]')
            calls = []
            for stage in ('parts', 'blend', 'train'):
                args = argparse.Namespace(artifact=artifact, stage=stage, seed=17)
                runner = NativeRunner(args, copy.deepcopy(config))
                runner.run = lambda command: calls.append(list(map(str, command)))
                with patch('stage.require_files'), patch('stage.alias'):
                    runner.execute()
            commands = [c for c in calls if Path(c[0]).name == 'ns-train']
            self.assertEqual(len(commands), 4)
            for command in commands:
                parsed = tyro.cli(AnnotatedBaseConfigUnion, args=command[1:])
                self.assertEqual(parsed.machine.seed, 17)
                self.assertEqual(parsed.max_num_iterations, 2)
            self.assertEqual(commands[0][-1], '0')
            self.assertEqual(commands[1][-1], '1')
            config['runner']['profile'] = 'fast'
            calls.clear()
            for stage in ('parts', 'blend', 'train'):
                args = argparse.Namespace(artifact=artifact, stage=stage, seed=17)
                runner = NativeRunner(args, copy.deepcopy(config))
                runner.run = lambda command: calls.append(list(map(str, command)))
                with patch('stage.require_files'), patch('stage.alias'):
                    runner.execute()
            for command in [c for c in calls if Path(c[0]).name == 'ns-train']:
                parsed = tyro.cli(AnnotatedBaseConfigUnion, args=command[1:])
                self.assertEqual(parsed.max_num_iterations, 2)
                self.assertEqual(parsed.steps_per_eval_all_images, 0)
                self.assertEqual(parsed.optimizers['means']['scheduler'].max_steps, 2)

    def test_failed_command_preserves_exit_and_timing(self):
        args = argparse.Namespace(artifact=Path('/tmp/unused-freeartgs-test'), stage='tracking', seed=0)
        runner = NativeRunner(args, {})
        with patch('stage.subprocess.run', return_value=subprocess.CompletedProcess(['false'], 19)):
            with self.assertRaises(subprocess.CalledProcessError) as error:
                runner.run(['false'])
        self.assertEqual(error.exception.returncode, 19)
        self.assertEqual(runner.timings[0]['exit_code'], 19)

    def test_partial_tracking_cannot_be_marked_complete(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            window = root / 'window_00000'
            window.mkdir()
            (window / 'window_info.json').write_text(json.dumps(dict(frame_indices=[0, 1])))
            (window / 'optimized_transformations.npz').write_bytes(b'fixture')
            for i in (0, 1):
                (window / f'seg_map_{i:05d}.npy').write_bytes(b'fixture')
            validate_tracking(root, 2)
            with self.assertRaisesRegex(ValueError, 'Tracking is incomplete'):
                validate_tracking(root, 3)


if __name__ == '__main__':
    unittest.main()
