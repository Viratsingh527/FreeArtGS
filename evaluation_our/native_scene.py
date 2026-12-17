"""Load the saved FreeArtGS model and establish its gauge from one camera."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(ROOT / 'process-observatory'))


def matrix4(value):
    result = np.eye(4)
    result[:len(value), :len(value[0])] = value
    return result


def joint_transform(kind, axis, origin, value):
    result = np.eye(4)
    axis = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)
    if kind == 'revolute':
        result[:3, :3] = Rotation.from_rotvec(axis * value).as_matrix()
        result[:3, 3] = origin - result[:3, :3] @ origin
    else:
        result[:3, 3] = axis * value
    return result


class NativeScene:
    def __init__(self, artifact, source):
        from nerfstudio.utils.eval_utils import eval_setup

        self.artifact, self.source = Path(artifact), Path(source)
        self.output = self.artifact / 'model/splatfacto-art'
        self.art = json.loads((self.output / 'articulation.json').read_text())
        self.gt = json.loads((self.source / 'ground_truth/joint.json').read_text())['joint']
        self.preparation = json.loads((self.source / 'preparation.json').read_text())
        self.cameras = json.loads((self.output / 'transforms_train.json').read_text())
        self.indices = np.asarray([int(Path(frame['file_path']).stem) for frame in self.cameras])
        self.times = np.asarray(self.preparation['train_original_indices'])[self.indices]
        self.values = np.asarray([frame['angle_rad' if self.art['joint_type'] == 'revolute' else 'distance']
                                  for frame in self.art['frames']])
        if len(self.values) != len(self.cameras):
            raise ValueError('Exported parameter order cannot be paired with the saved camera/image order')
        gt_cameras = np.load(self.source / 'camera_pose.npy')
        # Native --world-frame camera exports use OpenCV; GT is OpenGL.
        pred_camera = matrix4(self.cameras[0]['transform']) @ np.diag([1., -1., -1., 1.])
        self.align = gt_cameras[self.indices[0]] @ np.linalg.inv(pred_camera)
        self.axis = self.align[:3, :3] @ np.asarray(self.art['joint_axis_world'])
        self.axis /= np.linalg.norm(self.axis)
        self.origin = self.align[:3, :3] @ np.asarray(self.art['joint_origin_world']) + self.align[:3, 3]
        self.end_value = self.value_at(self.preparation['frames'] // 2)
        self.config, self.pipeline, self.checkpoint, self.step = eval_setup(self.output / 'config.yml')
        self.model = self.pipeline.model
        self.model.eval()
        self.device = self.model.means.device
        self.dp = self.pipeline.datamanager.train_dataparser_outputs
        self.dp_matrix = matrix4(self.dp.dataparser_transform.cpu().numpy())
        self.scale = float(self.dp.dataparser_scale)
        self.to_gt = self.align @ np.linalg.inv(self.dp_matrix)
        self.saved_param0 = self.model.joint_params[0].detach().clone()
        self.mobile = (self.model.part_weights.detach().flatten() > .5)
        if self.model.motion_part == 0:
            self.mobile = ~self.mobile

    def value_at(self, original_time):
        order = np.argsort(self.times)
        return float(np.interp(original_time, self.times[order], self.values[order]))

    def absolute_param(self, relative_value):
        return self.saved_param0 + relative_value * (self.scale if self.art['joint_type'] == 'prismatic' else 1.)

    @torch.no_grad()
    def points_at(self, relative_value):
        transformed, _ = self.model.apply_joint_transform(
            self.model.means, self.model.quats, self.absolute_param(relative_value))
        positions = torch.where(self.mobile[:, None], transformed, self.model.means)
        matrix = torch.as_tensor(self.to_gt, device=self.device, dtype=positions.dtype)
        return (positions / self.scale) @ matrix[:3, :3].T + matrix[:3, 3]

    @torch.no_grad()
    def render(self, c2w_gl, focal, size, relative_value, background=None):
        from nerfstudio.cameras.cameras import Cameras

        world_pose = np.linalg.inv(self.align) @ c2w_gl
        pose = self.dp_matrix @ world_pose
        pose[:3, 3] *= self.scale
        intrinsics = [torch.tensor([float(value)], dtype=torch.float32, device=self.device) for value in focal]
        camera = Cameras(camera_to_worlds=torch.tensor(pose[None, :3], dtype=torch.float32, device=self.device),
                         fx=intrinsics[0], fy=intrinsics[1], cx=intrinsics[2], cy=intrinsics[3],
                         height=torch.tensor([int(size[0])], device=self.device, dtype=torch.int32),
                         width=torch.tensor([int(size[1])], device=self.device, dtype=torch.int32),
                         metadata={'frame_index': torch.zeros((1, 1), dtype=torch.long, device=self.device)})
        saved_background = self.model.config.background_color
        try:
            self.model.joint_params.data[0].copy_(self.absolute_param(relative_value))
            if background is not None:
                self.model.config.background_color = background
            result = self.model.get_outputs(camera)
        finally:
            self.model.joint_params.data[0].copy_(self.saved_param0)
            self.model.config.background_color = saved_background
        return result['rgb'].permute(2, 0, 1).clamp(0, 1), result['depth'] / self.scale, result['accumulation']
