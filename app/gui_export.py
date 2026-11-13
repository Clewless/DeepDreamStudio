"""Video export planning without dialogs, widgets, or subprocess lifecycle state."""

from __future__ import annotations

import os
from dataclasses import dataclass

from .gui_helpers import venv_python
from .gui_job import GenerationJob
from .model_data import read_video_frames_meta, suggest_video_name_from_meta


@dataclass(frozen=True)
class VideoExportRequest:
    """Snapshot export settings before launching a background encode."""

    frames_dir: str
    out_path: str
    fps: float
    quality: str
    crf: int
    audio_from: str | None = None
    # Named preset whose geometry (1x/2x) applies even when the CRF was edited.
    preset: str | None = None

    def build_cmd(self) -> list[str]:
        cmd = [
            venv_python(),
            "-m",
            "app.deepdream",
            "--encode-frames",
            self.frames_dir,
            "--out",
            self.out_path,
            "--fps",
            f"{self.fps:.2f}",
        ]
        quality = (self.preset or self.quality).lower()
        if quality in ("small", "balanced", "lossless"):
            cmd += ["--video-quality", quality]
        cmd += ["--crf", str(self.crf)]
        if self.audio_from and os.path.isfile(self.audio_from):
            cmd += ["--encode-audio-from", self.audio_from]
        return cmd


def suggest_video_name(
    *,
    job: GenerationJob | None,
    frames_dir: str | None,
    source: str | None,
    mode: str | None,
    crf: int,
    out_dir: str,
) -> str:
    """Combine the generating job and persisted metadata into a non-conflicting name."""
    meta = read_video_frames_meta(frames_dir) if frames_dir else {}
    return suggest_video_name_from_meta(
        meta,
        out_dir=out_dir,
        crf=crf,
        job=job,
        source_fallback=source,
        mode_fallback=mode,
    )
