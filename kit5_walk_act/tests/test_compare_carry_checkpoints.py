import json
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from compare_carry_checkpoints import ranking_key, runtime_actions, verify_checkpoint_split


def test_chunk_schedule_uses_the_first_prediction_until_the_queue_is_empty():
    chunks = torch.arange(24).reshape(6, 4, 1).float()
    actual = runtime_actions(chunks, "chunk3").flatten().tolist()
    assert actual == [0, 1, 2, 12, 13, 14]


def test_temporal_ensemble_handles_the_filled_window_and_episode_reset():
    chunks = torch.arange(28).reshape(7, 4, 1).float()
    expected = []
    for frame in range(len(chunks)):
        start = max(0, frame - chunks.shape[1] + 1)
        predictions = torch.stack([chunks[i, frame - i, 0] for i in range(start, frame + 1)])
        weights = torch.exp(-0.01 * torch.arange(len(predictions)))
        expected.append(torch.sum(predictions * weights) / weights.sum())
    assert torch.allclose(runtime_actions(chunks, "te").flatten(), torch.stack(expected), atol=1e-5)
    assert runtime_actions(chunks[:1], "te").item() == 0


def test_te_grasp_then_fresh_chunk_queue_from_the_switch_frame():
    chunks = torch.arange(32).reshape(8, 4, 1).float()
    actual = runtime_actions(chunks, "tegrasp2", switch=3).flatten()
    assert torch.allclose(actual[:3], runtime_actions(chunks[:3], "te").flatten())
    assert actual[3:].tolist() == [12, 13, 20, 21, 28]  # queue restarts at frame 3: chunk 3, chunk 5, chunk 7
    with pytest.raises(ValueError):
        runtime_actions(chunks, "tegrasp2")


def test_split_matches_checkpoint_and_ranking_prioritizes_event_order(tmp_path):
    path = tmp_path / "train_config.json"
    path.write_text(json.dumps(dict(dataset=dict(episodes=[1, 0, 2, 3], eval_split=0.375))))
    verify_checkpoint_split(tmp_path, {2, 3}, 4)
    with pytest.raises(ValueError, match="validation split"):
        verify_checkpoint_split(tmp_path, {0, 3}, 4)
    row = dict(unsafe_episodes=0, gate_passes=4, missing_events=0, time_mae_s=1.0, grasp_mean_error_pulses=30)
    other = dict(row, unsafe_episodes=1, gate_passes=5, time_mae_s=0.5)
    assert ranking_key(row) < ranking_key(other)
