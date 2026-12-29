import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import create_dataset


def observation(t):
    data = {
        "robot0_joint_pos": np.full(7, t),
        "robot0_gripper_qpos": np.full(2, t),
        "robot0_eef_pos": np.full(3, t),
        "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
    }
    for camera in ("agentview", "robot0_eye_in_hand"):
        data[camera + "_image"] = np.full((2, 2, 3), t, dtype=np.uint8)
        data[camera + "_depth"] = np.full((2, 2, 1), t, dtype=float)
    return data


class DatasetConversionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "out/suite/task_demo.hdf5"
        task = self.root / "bddl_files/suite/task.bddl"
        task.parent.mkdir(parents=True)
        task.write_text("(define (problem example))")
        info = dict(problem_name="example", domain_name="test", language_instruction="")
        with h5py.File(self.root / "raw.hdf5", "w") as f:
            data = f.create_group("data")
            data.attrs.update(
                env="example",
                env_info="{}",
                problem_info=json.dumps(info),
                bddl_file_name=str(task),
            )
            demo = data.create_group("demo_1")
            demo.attrs["model_file"] = "<mujoco/>"
            demo["states"] = np.arange(8)[:, None]
            demo["actions"] = np.arange(20, 28)[:, None]

        self.env = Mock()
        self.env.sim.model.get_xml.return_value = "<mujoco/>"
        self.env.get_robot_state_vector.side_effect = lambda obs: obs["robot0_joint_pos"]
        self.env.step.side_effect = lambda a: (observation(a[0] - 19), 0, False, {})
        self.env.sim.get_state.return_value = np.zeros(1)
        self.env._get_observations.side_effect = lambda force_update: observation(
            self.env.sim.set_state_from_flattened.call_args[0][0][0] if force_update else -1
        )

    def convert(self, *options):
        cmd = [
            "create_dataset.py",
            "--demo-file",
            str(self.root / "raw.hdf5"),
            "--dataset-path",
            str(self.root / "out"),
            *options,
        ]
        task = patch.dict(create_dataset.TASK_MAPPING, example=lambda **kw: self.env)
        model_xml = patch.object(
            create_dataset.libero_utils, "postprocess_model_xml", return_value="<mujoco/>"
        )
        with patch.object(sys, "argv", cmd), task, model_xml:
            create_dataset.main()

    def test_recorded_states_are_pre_action_in_both_cameras(self):
        self.convert("--use-camera-obs", "--use-depth", "--use-recorded-states")
        self.env.step.assert_not_called()
        with h5py.File(self.path, "r") as f:
            self.assertEqual(f["data"].attrs["observation_source"], "recorded_state")
            d = f["data/demo_0"]
            np.testing.assert_array_equal(d["actions"][:, 0], [25, 26, 27])
            np.testing.assert_array_equal(d["states"][:, 0], [5, 6, 7])
            for field in (
                "joint_states",
                "gripper_states",
                "ee_pos",
                "agentview_rgb",
                "eye_in_hand_rgb",
                "agentview_depth",
                "eye_in_hand_depth",
            ):
                np.testing.assert_array_equal(
                    d["obs"][field][:].reshape(3, -1)[:, 0], [5, 6, 7]
                )
            np.testing.assert_array_equal(d["robot_states"][:, 0], [5, 6, 7])

    def test_default_keeps_post_action_observations_and_protects_existing_file(self):
        self.convert("--use-camera-obs")
        self.assertEqual(self.env.step.call_count, 8)
        with self.assertRaises(FileExistsError):
            self.convert("--use-camera-obs")
        with h5py.File(self.path, "r") as f:
            self.assertEqual(f["data"].attrs["observation_source"], "action_replay")
            d = f["data/demo_0"]
            np.testing.assert_array_equal(d["obs/joint_states"][:, 0], [6, 7, 8])
            np.testing.assert_array_equal(d["actions"][:, 0], [25, 26, 27])

    def test_recorded_states_without_cameras(self):
        self.convert("--use-recorded-states")
        self.env.render.assert_not_called()
        with h5py.File(self.path, "r") as f:
            self.assertEqual(f["data"].attrs["total"], 3)
            d = f["data/demo_0"]
            self.assertEqual(d.attrs["num_samples"], 3)
            self.assertNotIn("agentview_rgb", d["obs"])
            np.testing.assert_array_equal(d["obs/joint_states"][:, 0], [5, 6, 7])
