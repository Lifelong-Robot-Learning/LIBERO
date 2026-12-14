"""Regression tests for resetting the benchmark environment wrapper."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.fixture
def control_env(monkeypatch, tmp_path):
    benchmark = Path(__file__).resolve().parents[1] / "libero" / "libero"
    (tmp_path / "config.yaml").write_text(
        json.dumps({"assets": str(benchmark / "assets")}), encoding="utf-8"
    )
    monkeypatch.setenv("LIBERO_CONFIG_PATH", str(tmp_path))

    from libero.libero.envs.env_wrapper import ControlEnv

    env = ControlEnv.__new__(ControlEnv)
    env.env = Mock()
    return env


def test_reset_retries_placement_failure(control_env):
    from robosuite.utils.errors import RandomizationError

    observation = {"joint_position": [0.0]}
    control_env.env.reset.side_effect = [RandomizationError(), observation]

    assert control_env.reset() == observation
    assert control_env.env.reset.call_count == 2


@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt])
def test_reset_propagates_other_failures(control_env, failure):
    control_env.env.reset.side_effect = [failure(), {"joint_position": [0.0]}]

    with pytest.raises(failure):
        control_env.reset()
    assert control_env.env.reset.call_count == 1
