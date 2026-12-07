#!/usr/bin/env python
"""Serve a pi0.5 checkpoint over LeRobot remote inference.

pi0.5 checkpoints trained with ``empty_cameras=N`` keep synthetic
``observation.images.empty_camera_i`` entries in ``config.input_features``.
Remote admission must advertise only the real robot observations, while the
policy's ``prepare_images()`` pads those synthetic slots internally (masked).
Hide the synthetic entries only during ``validate_chunk_input_features``,
which is called once at startup; afterwards the config is restored so the
policy keeps the same 3-camera prefix layout it was trained with.

Usage:
    python serve_pi05.py --config_path=server.yaml
"""

from __future__ import annotations

import lerobot.policies.pi05.modeling_pi05 as pi05

_EMPTY_PREFIX = "observation.images.empty_camera_"
_original = pi05.PI05Policy.validate_chunk_input_features


def _validate_without_empty_cameras(self, features):
    input_features = self.config.input_features or {}
    hidden = {
        name: input_features.pop(name)
        for name in list(input_features)
        if name.startswith(_EMPTY_PREFIX)
    }
    try:
        return _original(self, features)
    finally:
        input_features.update(hidden)


pi05.PI05Policy.validate_chunk_input_features = _validate_without_empty_cameras

from lerobot.scripts.lerobot_policy_server import main  # noqa: E402

if __name__ == "__main__":
    main()
