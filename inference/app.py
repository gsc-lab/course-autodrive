"""추론기 메인 루프: 입력 → 자율주행 상태 규칙 → (새 사진이 오면) 예측 → 차량 → 기록 → 상태 표시.

주 루프, 감시 스레드, 신호 처리, 종료 순서는 수집기와 같은 것을 쓴다 (common/driveapp.py 의 DriveApp).
여기에는 추론기만의 일이 있다: 모델 열기, 사진마다의 예측, 예측 기록, 추론기의 화면.

예측은 수동 운전 중에도 계속한다. 상태줄에서 "사람은 이렇게 꺾는데 모델은 저렇게 답한다"를 바로 볼 수 있고,
기록(CSV)으로 둘을 나중에 견줄 수 있다. ○ 를 누르면 그 예측이 그대로 조향이 된다.
"""
from __future__ import annotations

import csv
import json
import logging
import os
import platform
import shutil
import threading
import time
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import cv2

from common import __version__
from common.bgio import BackgroundWriter
from common.config import Config, config_snapshot
from common.display import DisplayState
from common.driveapp import DriveApp, _safe_write
from common.hw.base import FORWARD
from common.inputs.base import STATUS_AUTO, STATUS_ERROR, STATUS_IDLE
from inference.bundle import ModelBundle
from inference.engine import open_backend
from inference.predict import Prediction, Predictor
from inference.state import AutoLogic

log = logging.getLogger("inference")

MARK_FLASH_SEC = 0.3        # □ 를 누르면 도트 매트릭스 전체가 이만큼 켜진다
LEVEL_SHOW_SEC = 1.0        # 수동 운전 중에 속도 단계를 바꾸면 도트 매트릭스에 이만큼 보여 준다 (자율주행 중에는 늘 보인다)
LOG_FLUSH_SEC = 1.0         # 기록 파일을 디스크로 내보내는 주기
LOG_PENDING_MAX = 3000      # 아직 쓰지 못한 줄이 이만큼 밀리면 새 줄을 버린다 (초당 30줄이면 100초 분량)
LOG_CLOSE_SEC = 15.0        # 끝낼 때 밀린 줄과 사진을 마저 쓰도록 기다리는 시간 (차는 이미 서 있다)
LOG_SYNC_SEC = 2.0          # 이 주기로 쓴 것을 디스크에 확정한다 (전원이 끊길 때 잃는 양)
FRAME_PENDING_MAX = 150     # 아직 쓰지 못한 사진이 이만큼 밀리면 새 사진을 버린다 (0.2초 간격이면 30초 분량, 한 장 약 0.1 MB)
FRAMES_DIR = "frames"       # 기록 폴더 안에서 사진을 두는 곳
DRIVE_SCHEMA_VERSION = 1    # drive_meta.json 의 형식 번호
KEYBOARD_AUTO_SEC = 30.0    # 키보드로 몰 때 safety.deadman_sec 가 0(끔)이어도 자율주행에는 이 한도를 건다
WARMUP_RUNS = 5             # 시작할 때 미리 돌려 보는 횟수


def fit_line(text: str, width: int) -> str:
    """터미널 한 줄(width 칸)에 들어가게 자른다. 한글은 두 칸이고, 터미널마다 폭이 다른 글자(° 등)도 두 칸으로 센다.

    상태줄이 터미널 폭을 넘으면 줄이 바뀌어, 1초에 다섯 줄씩 화면이 밀려 올라가고 경고가 화면 밖으로 사라진다."""
    out, used = [], 0
    for ch in text:
        w = 2 if unicodedata.east_asian_width(ch) in "WFA" else 1
        if used + w > width:
            break
        out.append(ch)
        used += w
    return "".join(out)


class DriveLog:
    """주행 한 번의 기록 폴더: <recording.root>/drives/<시각>_<모델>/

        drive.csv         사진 한 장에 한 줄. 열: 시각, 모드(manual | auto), 쓰기로 한 각도, 이 사진만의 각도와 확률,
                          클래스별 확률, 차에 낸 각도와 속도, 사진이 몇 ms 전 것인지, 전처리 + 추론 시간,
                          그때 있었던 일(note: 자율주행 시작·끝과 이유, □ 표시), 저장한 사진의 파일 이름(frame)
        drive_meta.json   이 주행 전체의 정보: 모델, 설정 사본, 속도 단계, 줄 수와 사진 수. 시작할 때 쓰고 끝낼 때 고쳐 쓴다
        frames/           주행 중 사진 (JPEG). drive.csv 의 frame 열이 파일 이름을 가리킨다

    수동 운전 중의 줄에서는 '차에 낸 각도'가 사람이 꺾은 각도이므로, 모델의 예측과 견줄 수 있다.
    사진의 파일 이름에는 각도를 넣지 않는다 (수집기의 사진과 다르다): 자율주행 중의 각도는 사람이 아니라 모델의 답이어서,
    가공 프로그램이 이 사진을 학습용 사진으로 읽으면 안 된다. 각도는 drive.csv 에만 있다.
    새 열은 끝에만 더한다: 열 이름으로 읽는 도구는 예전 기록도 그대로 읽는다.

    파일에 쓰는 일은 뒤의 스레드가 한다 (common/bgio.py). 주 루프는 내용만 넘기고 기다리지 않는다:
    2026-11-24 실차에서 자율주행 중 주 루프가 0.68초 멈췄고, SD 카드가 바쁠 때 이 파일의 flush 가 1.19초까지 막혔다.
        failed          쓰다가 난 오류 (디스크가 가득 참 등). 주 루프가 보고 기록을 그만둔다
        dropped         디스크가 밀려 버린 줄 수
        frames_dropped  디스크가 밀려 버린 사진 수
    """

    def __init__(self, root: str | Path, run_id: str, classes: list, meta: Optional[dict] = None,
                 jpeg_quality: int = 95, frames: bool = True):
        parent = Path(root) / "drives"
        parent.mkdir(parents=True, exist_ok=True)
        safe = "".join("_" if ch in '/\\:*?"<>| ' else ch for ch in run_id)
        self.started_at = datetime.now()
        base = f"{self.started_at:%Y%m%d_%H%M%S}_{safe}"
        self.folder, n = parent / base, 2
        while self.folder.exists():                     # 같은 초에 두 번 시작했다
            self.folder = parent / f"{base}_{n}"
            n += 1
        self.folder.mkdir()
        self.frames_dir = self.folder / FRAMES_DIR
        self.keeps_frames = bool(frames)
        if self.keeps_frames:
            self.frames_dir.mkdir()
        self.path = self.folder / "drive.csv"
        self._f = open(self.path, "w", newline="", encoding="utf-8")
        self._w = csv.writer(self._f)
        self._w.writerow(["t_iso", "t_mono", "mode", "pred_angle", "raw_angle", "confidence",
                          *[f"p_{c}" for c in classes], "applied_angle", "speed", "frame_age_ms", "infer_ms", "note", "frame"])
        self._f.flush()
        self._n_classes = len(classes)
        self._notes: list = []
        self._flushed = time.monotonic()
        self._closed = False
        self.rows = 0                       # 쓰기로 한 줄 수 (버린 줄은 세지 않는다)
        self.jpeg_quality = int(jpeg_quality)
        self.frames = 0                     # 디스크에 쓴 사진 수 (쓰는 스레드가 센다)
        self.frames_dropped = 0             # 디스크가 밀려 버린 사진 수
        self._frames_waiting = 0            # 맡겼지만 아직 쓰지 못한 사진 수
        self._frames_refused = 0            # 쓰는 줄이 가득 차서 맡기지 못한 사진 수 (dropped 는 줄 수라서 여기서 뺀다)
        self._frames_lock = threading.Lock()
        self.meta = dict(meta or {})        # drive_meta.json 에 함께 적을 것 (모델, 설정 사본 등)
        self._write_meta(ended=False)       # 시작할 때는 바로 쓴다 (아직 달리지 않는다)
        self._io = BackgroundWriter("drive-log", LOG_PENDING_MAX)     # 여기부터 파일은 이 스레드만 만진다
        # 디스크 확정(fsync)은 또 다른 스레드가 한다. 쓰는 스레드가 하면, SD 카드가 바쁠 때 확정 한 번이 몇 초씩 걸려 그동안
        # 줄과 사진이 밀린다 (2026-11-30 보드: 사진이 6초 동안 빠지고, 끝낼 때 5초 안에 마저 쓰지 못해 마지막 1.7초의 줄을 잃었다)
        self._unsynced: list = []           # 아직 디스크에 확정하지 않은 사진
        self._sync_lock = threading.Lock()
        self._sync_stop = threading.Event()
        self._sync_thread = threading.Thread(target=self._sync_loop, name="drive-sync", daemon=True)
        self._sync_thread.start()

    @property
    def failed(self) -> Optional[BaseException]:
        return self._io.failed

    @property
    def dropped(self) -> int:
        return self._io.dropped - self._frames_refused

    def note(self, text: str) -> None:
        """다음 줄에 함께 적을 일."""
        self._notes.append(text.replace("\n", " "))

    # ------------------------------------------------------------------ 사진
    def save_frame(self, frame_bgr, ts: Optional[datetime] = None) -> str:
        """사진 한 장을 저장하라고 맡긴다. 돌려주는 값은 파일 이름, 저장하지 않았으면(디스크가 밀림, 사진을 남기지 않는 설정) "".

        JPEG 로 만드는 것까지만 여기서 하고(몇 ms, 디스크와 무관) 파일은 뒤의 스레드가 쓴다. 기다리지 않는다."""
        if not self.keeps_frames or self._closed:
            return ""
        with self._frames_lock:
            if self._frames_waiting >= FRAME_PENDING_MAX:      # 디스크가 멈춰 있다: 사진을 쌓아 두지 않고 버린다
                self.frames_dropped += 1
                return ""
        try:
            ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        except Exception:                               # 사진 한 장 때문에 주행이 멈추면 안 된다
            ok = False
        if not ok:
            self.frames_dropped += 1
            return ""
        ts = ts or datetime.now()
        name, data = f"{ts:%Y%m%d_%H%M%S}_{ts.microsecond // 1000:03d}.jpg", buf.tobytes()
        with self._frames_lock:
            self._frames_waiting += 1
        if not self._io.submit(lambda: self._write_frame(name, data)):
            with self._frames_lock:
                self._frames_waiting -= 1
                self._frames_refused += 1
            self.frames_dropped += 1
            return ""
        return name

    def _write_frame(self, name: str, data: bytes) -> None:
        """(쓰는 스레드) 사진 파일을 쓴다."""
        try:
            (self.frames_dir / name).write_bytes(data)
            self.frames += 1
            with self._sync_lock:
                self._unsynced.append(self.frames_dir / name)
        finally:
            with self._frames_lock:
                self._frames_waiting -= 1

    # ------------------------------------------------------------------ 줄
    def _write(self, fields: list, flush: bool) -> None:
        """(쓰는 스레드) 한 줄을 쓰고, 때가 됐으면 디스크로 내보낸다."""
        self._w.writerow(fields)
        if flush:
            self._f.flush()

    def _sync_loop(self) -> None:
        while not self._sync_stop.wait(LOG_SYNC_SEC):
            self._sync()

    def _sync(self) -> None:
        """(확정 스레드) 지금까지 쓴 것을 디스크에 확정한다. 하지 않으면 전원이 끊길 때 마지막 수십 초가 0바이트 파일로 남는다
        (수집기의 2026-11-10 두 세션에서 27장씩). 주 루프와도, 쓰는 스레드와도 따로 돈다."""
        with self._sync_lock:
            paths, self._unsynced = self._unsynced, []
        try:
            os.fsync(self._f.fileno())
            for p in paths:
                fd = os.open(p, os.O_RDWR)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            if paths and os.name == "posix":            # 새 파일 이름(디렉터리 항목)도 확정
                dfd = os.open(self.frames_dir, os.O_RDONLY)
                try:
                    os.fsync(dfd)
                finally:
                    os.close(dfd)
        except (OSError, ValueError) as e:              # 확정 실패로 기록을 그만두지는 않는다 (ValueError: 이미 닫은 파일)
            log.debug("디스크 확정 실패: %s", e)

    def row(self, now: float, mode: str, pred: Prediction, applied_angle: int, speed: int, frame_age: float,
            frame: str = "") -> bool:
        """한 줄을 쓰라고 맡긴다 (기다리지 않는다). 디스크가 밀려 버렸으면 False: 적어 둔 일(note)은 다음 줄에 붙는다."""
        fields = [datetime.now().isoformat(timespec="milliseconds"), f"{now:.3f}", mode, pred.angle, pred.raw_angle,
                  f"{pred.confidence:.4f}", *[f"{p:.4f}" for p in pred.probs], applied_angle, speed,
                  f"{frame_age * 1e3:.0f}", f"{pred.ms:.2f}", "; ".join(self._notes), frame]
        flush = now - self._flushed >= LOG_FLUSH_SEC
        if not self._io.submit(lambda: self._write(fields, flush)):
            return False
        self._notes.clear()
        self.rows += 1
        if flush:
            self._flushed = now
        return True

    # ------------------------------------------------------------------ 주행 정보
    def _write_meta(self, ended: bool) -> None:
        """drive_meta.json 을 지금 쓴다 (시작과 끝에서만 부른다)."""
        d = {
            "schema_version": DRIVE_SCHEMA_VERSION,
            "kind": "drive",
            "drive": self.folder.name,
            "started_at": self.started_at.isoformat(timespec="seconds"),
            "ended_at": datetime.now().isoformat(timespec="seconds") if ended else None,
            "tool": {"name": "inference", "version": __version__},
            "host": {"node": platform.node(), "platform": platform.platform(), "python": platform.python_version()},
            # 아래 넷은 끝낼 때 채운다. ended_at 이 비어 있으면(전원이 끊김, 디스크가 멈춰 끝까지 쓰지 못함) 이 값도 비어 있다:
            # 그때는 drive.csv 의 줄과 frames/ 의 파일을 직접 센다
            "rows": self.rows if ended else None,
            "rows_dropped": self.dropped if ended else None,
            "frames_saved": self.frames if ended else None,
            "frames_dropped": self.frames_dropped if ended else None,
        }
        d.update(self.meta)
        tmp = self.folder / "drive_meta.json.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=2)
        tmp.replace(self.folder / "drive_meta.json")

    def close(self, timeout: float = LOG_CLOSE_SEC) -> bool:
        """밀린 줄과 사진을 마저 쓰고 파일을 닫는다. 시간 안에 끝내지 못했으면(디스크가 멈춤) False."""
        if self._closed:
            return True
        self._closed = True
        if self._notes:                                    # 마지막 사진 뒤에 있었던 일도 남긴다
            fields = [datetime.now().isoformat(timespec="milliseconds"), f"{time.monotonic():.3f}", "", "", "", "",
                      *[""] * self._n_classes, "", "", "", "", "; ".join(self._notes), ""]
            self._io.submit(lambda: self._write(fields, True))
            self._notes.clear()
        drained = self._io.close(timeout)
        self._sync_stop.set()
        self._sync_thread.join(2.0)
        if not drained:                                    # 파일은 쓰는 스레드가 잡고 있다: 닫지 않고 둔다
            log.warning("예측 기록을 끝까지 쓰지 못했습니다 (디스크가 응답하지 않음): %s", self.folder)
            return False
        self._f.flush()                                    # 쓰는 스레드는 끝났다: 남은 것을 내보내고 확정한다 (차는 이미 서 있다)
        self._sync()
        self._f.close()
        try:
            self._write_meta(ended=True)
        except OSError as e:
            log.warning("주행 정보 파일을 고쳐 쓰지 못했습니다: %s", e)
        return True

    def abandon(self) -> None:
        """기다리지 않고 기록을 그만둔다 (쓰다가 실패했을 때 주 루프에서)."""
        self._closed = True
        self._sync_stop.set()
        self._io.stop_soon()


class Autopilot(DriveApp):
    title = "자율주행"
    log = log

    def __init__(self, cfg: Config, bundle: ModelBundle, mock: bool = False, input_override: Optional[str] = None,
                 skip_checks: bool = False, check_only: bool = False, backend: str = "auto"):
        self.bundle = bundle
        self.backend_kind = backend
        self.predictor: Optional[Predictor] = None
        self.drive_log: Optional[DriveLog] = None
        self.last: Optional[Prediction] = None      # 가장 최근 예측
        self.first: Optional[Prediction] = None     # 시작할 때 한 번 돌려 본 예측 (점검 보고용)
        self._frame_t: Optional[float] = None       # 가장 최근에 예측한 사진의 시각
        self._drop_warned = False                   # '디스크가 느려 기록을 버린다'는 경고는 한 번만
        self._level_until = 0.0                     # 수동 운전 중에 속도 단계를 보여 주는 마감 시각
        self._frame_saved_t = float("-inf")         # 기록 폴더에 사진을 마지막으로 남긴 시각
        self._frame_wanted = False                  # □ 를 눌렀다: 차가 서 있어도 다음 사진을 남긴다
        self._frame_drop_warned = False             # '디스크가 느려 사진을 버린다'는 경고는 한 번만
        super().__init__(cfg, mock=mock, input_override=input_override, skip_checks=skip_checks, check_only=check_only)

    # ------------------------------------------------------------------ 시작
    def _before_input(self) -> None:
        """모델을 연다. 패드를 잡기 전에 하므로, 쓸 수 없는 모델이면 아무것도 건드리지 않고 끝난다."""
        self._show(DisplayState(busy=True), time.monotonic())           # 가운데 점: 준비 중
        inf = self.cfg.inference
        backend = open_backend(self.bundle, self.backend_kind, inf.precision, say=lambda m: _safe_write(m + "\r\n"))
        self.predictor = Predictor(self.bundle, backend, inf.smoothing, inf.window, inf.ema_alpha)
        frame, _ = self.camera.read()
        if frame is None:
            raise RuntimeError("카메라에서 사진을 읽지 못했습니다")
        for _ in range(WARMUP_RUNS):                                    # 미리 돌려 본다: 첫 추론은 수십 ms 로 느리다
            self.first = self.predictor(frame)
        self.predictor.reset()
        log.info("모델 %s | 조향 단계 %s | 입력 %s | %s | 흔들림 줄이기 %s",
                 self.bundle.run_id, self.bundle.classes, list(self.bundle.input_shape), backend.note, inf.smoothing)
        s = self.cfg.steering
        outside = [c for c in self.bundle.classes if not (s.min <= c <= s.max)]
        if outside:
            log.warning("모델의 조향 단계 %s 가 이 차의 조향 범위 %d~%d 밖입니다. 범위 끝으로 맞춰서 씁니다 "
                        "(다른 차의 사진으로 학습한 모델이면 이 차에서는 잘 달리지 못할 수 있습니다)", outside, s.min, s.max)

    def _make_logic(self) -> AutoLogic:
        # 자율주행은 손을 놓아도 달린다. 그래서 입력 장치가 끊겼을 때 차가 알 수 있어야만 켠다.
        name, block, timeout = self.input.name, "", 0.0
        if name == "ds4" and getattr(self.input, "link", None) is None:
            block = "패드 연결을 감시할 수 없습니다 (bash scripts/jetson_setup.sh install 을 했는지 확인하세요)"
        if name == "keyboard":
            # 키보드는 SSH 로 온다: Wi-Fi 가 끊겨도 차는 모른다. 진짜 차에서는 켜지 않고 (수동 운전만 된다),
            # 가짜 차량(--mock)에서만 무입력 한도를 걸고 켠다.
            timeout = self.cfg.safety.deadman_sec if self.cfg.safety.deadman_sec > 0 else KEYBOARD_AUTO_SEC
            if self.cfg.hardware.backend != "mock":
                block = "자율주행은 패드로만 켤 수 있습니다 (키보드는 연결이 끊겨도 차가 모릅니다). 패드를 켜고 다시 실행하세요"
        return AutoLogic(self.cfg, requires_deadman=self.input.requires_deadman, block_reason=block, no_input_timeout=timeout)

    def _open_outputs(self) -> None:
        if not self.cfg.inference.log:
            return
        cfg, b = self.cfg, self.bundle
        meta = {
            "model": {"run_id": b.run_id, "classes": list(b.classes), "onnx_sha256": b.onnx_sha256,
                      "preprocess": b.meta.get("preprocess"), "backend": self.predictor.backend.note},
            "auto_speeds": list(self.logic.speeds),
            "frame_interval_sec": cfg.inference.frame_interval_sec,
            "input_device": self.input.name, "camera": self.camera.props(), "mock": self.mock,
            "config": config_snapshot(cfg),
        }
        try:
            self.drive_log = DriveLog(cfg.recording.root, b.run_id, b.classes, meta=meta,
                                      jpeg_quality=cfg.camera.jpeg_quality, frames=cfg.inference.frame_interval_sec > 0)
            log.info("주행 기록: %s", self.drive_log.folder)
        except OSError as e:                                # 기록은 못 남겨도 달리는 데는 지장이 없다
            log.warning("예측 기록 파일을 만들지 못했습니다 (기록 없이 계속합니다): %s", e)

    def _extra_release_steps(self) -> list:
        steps = []
        if self.predictor is not None:
            steps.append(self.predictor.close)
        if self.drive_log is not None:
            steps.append(self._close_drive_log)
        return steps

    def _close_drive_log(self) -> None:
        dl, logic = self.drive_log, getattr(self, "logic", None)
        if dl is None:
            return
        if logic is not None:                               # 주행 정보 파일에 이 주행의 요약을 남긴다
            dl.meta["summary"] = {"auto_starts": logic.starts, "takeovers": logic.takeovers,
                                  "predictions": self.predictor.count if self.predictor is not None else 0,
                                  "loop_stalls": self.slow_steps}
        dl.close()

    def _target(self) -> Tuple[int, int, Optional[str]]:
        logic = self.logic
        return logic.angle, logic.effective_speed, logic.effective_direction

    def check_report(self) -> str:
        """점검 모드(--check)에서 보여 줄 한 줄."""
        p = self.first
        return (f"모델 {self.bundle.run_id} ({self.predictor.backend.note}). "
                f"지금 카메라 사진의 예측: {p.angle}° (확률 {p.prob:.2f}), 전처리 + 추론 {p.ms:.1f} ms")

    # ------------------------------------------------------------------ 루프
    def _step(self, now: float) -> None:
        logic, st = self.logic, self.logic.state

        self._predict(now)                  # 입력보다 먼저: ○ 를 누른 그 주기에 가장 새 예측이 준비돼 있다
        for ev in self.input.poll():
            logic.apply(ev, now)
        logic.tick(now)

        self._camera_failed(now)            # 카메라가 멈췄으면 여기서 자율주행이 꺼진다 (아래에서 함께 기록된다)
        if logic.pending_mark:
            logic.pending_mark = False
            self._flash_until = now + MARK_FLASH_SEC
            self._frame_wanted = True           # 표시한 순간의 사진은 차가 서 있어도 남긴다 (다음 사진, 같은 줄에 적힌다)
            self._note("mark")
        for kind, code, text in logic.changes:
            if kind == "level":
                self._level_until = now + LEVEL_SHOW_SEC
            log.info("%s", text)
            self._note(f"{kind} {code}")      # 기록(CSV)에는 영문 코드만: Excel 로 열어도 깨지지 않고 이유별로 세기 쉽다
            # 화면에는 한 줄씩 따로 남긴다 (상태줄은 그 아래에 다시 그려진다). 상태줄 끝에 붙이면 80칸 터미널에서 잘려,
            # 왜 꺼졌는지와 왜 켜지지 않는지를 읽을 수 없다.
            _safe_write("\r" + text + "\x1b[K\r\n")
        logic.changes.clear()

        self._apply_vehicle()

        if self._status_due(now):
            self.input.set_status(STATUS_ERROR if st.error else (STATUS_AUTO if logic.auto else STATUS_IDLE))
            self._print_status(now)
        self._show(DisplayState(auto=logic.auto, error=bool(st.error), flash=now < self._flash_until,
                                level=logic.level + 1, levels=len(logic.speeds),
                                show_level=now < self._level_until), now)

    def _predict(self, now: float) -> None:
        """새 사진이 왔으면 예측한다. 모델이 실패하면 차를 세우고 끝낸다 (그 값으로 몰면 안 된다)."""
        logic, st = self.logic, self.logic.state
        frame, t = self.camera.read()
        if frame is None or t == self._frame_t:
            return
        self._frame_t = t
        try:
            pred = self.predictor(frame)
        except Exception as e:
            if not st.error:
                st.error = f"추론 실패: {e}"
                log.error(st.error)
            logic.apply_stop()
            st.quit = True
            return
        self.last = pred
        logic.set_prediction(pred.angle, t)
        dl = self.drive_log
        if dl is not None:
            # 파일은 뒤의 스레드가 쓴다: 여기서는 줄의 내용만 넘기고 기다리지 않는다. 그 스레드가 쓰다 실패했으면
            # (디스크가 가득 참 등) 기록만 그만두고 주행은 계속한다.
            failure, kept = None, True
            try:
                name = self._save_frame(dl, frame, now)
                kept = dl.row(now, logic.mode, pred, logic.angle, logic.effective_speed, now - t, name)
                failure = dl.failed
            except (OSError, ValueError) as e:
                failure = e
            if failure is not None:
                log.warning("예측 기록을 쓰지 못해 기록을 그만둡니다 (주행은 계속합니다): %s", failure)
                dl.abandon()
                self.drive_log = None
            elif not kept and not self._drop_warned:
                self._drop_warned = True
                log.warning("디스크가 느려 예측 기록의 일부 줄을 버리고 있습니다 (주행은 계속합니다)")

    def _save_frame(self, dl: DriveLog, frame, now: float) -> str:
        """이 사진을 기록 폴더에 남길 때면 남기고 파일 이름을 돌려준다 (아니면 "").

        남기는 때: 차가 앞으로 달리는 동안 inference.frame_interval_sec 마다, 그리고 □ 를 누른 직후의 한 장.
        서 있는 동안과 후진 중에는 남기지 않는다 (수집기와 같다)."""
        every = self.cfg.inference.frame_interval_sec
        if every <= 0:
            return ""
        logic = self.logic
        driving = logic.effective_speed > 0 and logic.effective_direction == FORWARD
        if not (self._frame_wanted or (driving and now - self._frame_saved_t >= every)):
            return ""
        self._frame_wanted = False
        self._frame_saved_t = now
        name = dl.save_frame(frame)
        if not name and dl.frames_dropped and not self._frame_drop_warned:
            self._frame_drop_warned = True
            log.warning("디스크가 느려 주행 사진의 일부를 버리고 있습니다 (주행은 계속합니다)")
        return name

    def _note(self, text: str) -> None:
        if self.drive_log is not None:
            self.drive_log.note(text)

    def _slow_step(self, seconds: float) -> None:
        super()._slow_step(seconds)
        self._note(f"loop_stall ms={seconds * 1000:.0f}")   # 기록에도 남긴다: 이 줄 앞의 빈 구간이 주 루프가 멈춘 것임을

    # ------------------------------------------------------------------ 표시
    def _print_help(self) -> None:
        if self.input.name == "ds4":
            dm = " (L1 을 누르고 있는 동안만 달립니다)" if self.input.requires_deadman else ""
            msg = (f"DS4: ○ 자율주행 시작/정지{dm} | D패드 ↑↓ 속도 단계 | R2·L2·스틱·△ 을 건드리면 바로 수동 운전 | "
                   "□ 기록에 표시 | Options 종료"
                   f"\r\nSSH 가 끊겨도 계속 달립니다. 종료는 Options 버튼, 또는 다른 터미널에서  kill {os.getpid()}")
        else:
            msg = ("키보드: R 자율주행 시작/정지 | A/Z 속도 | ↑↓←→ Space 는 수동 운전 | M 기록에 표시 | Q/ESC 종료"
                   f"\r\n입력 없이 {self.logic.no_input_timeout:g}초가 지나면 자율주행이 꺼집니다 (키보드는 연결이 끊겨도 차가 모릅니다)")
        if self.logic.block_reason:
            msg += "\r\n[주의] 이 상태로는 자율주행을 켤 수 없습니다 (수동 운전만 됩니다): " + self.logic.block_reason
        _safe_write(msg + "\r\n")

    def _status_line(self) -> str:
        logic, st, p = self.logic, self.logic.state, self.last
        mode = "자율" if logic.auto else "수동"
        dead = "" if not self.input.requires_deadman else (" L1" if st.deadman_held else " --")
        # 괄호 안은 이 사진에서 그 각도의 확률. 흔들림 줄이기를 쓰면 각도는 최근 여러 장으로 고른 것이다
        pred = f"예측 {p.angle:03d} ({p.prob:.2f}) {p.ms:.1f}ms" if p is not None else "예측 없음"
        return (f"[{mode}] a={logic.angle:03d} v={logic.effective_speed:03d} {logic.effective_direction or 'stop':8s}{dead}"
                f" | {pred} | 자율주행 속도 {logic.level + 1}/{len(logic.speeds)} ({logic.auto_speed}%)")

    def _print_status(self, now: float) -> None:
        # 터미널 폭에 맞춰 자르고, 줄 끝까지 지운다 (\x1b[K): 앞 줄이 더 길었어도 꼬리가 남지 않는다
        width = max(20, shutil.get_terminal_size((80, 24)).columns - 1)
        _safe_write("\r" + fit_line(self._status_line(), width) + "\x1b[K")

    # ------------------------------------------------------------------ 종료
    def close(self) -> None:
        super().close()
        logic = getattr(self, "logic", None)
        if logic is not None and not self.check_only:
            dl = self.drive_log
            where = "" if dl is None else (f", 기록 {dl.folder} ({dl.rows}줄, 사진 {dl.frames}장"
                                           + (f", 디스크가 느려 버린 줄 {dl.dropped}" if dl.dropped else "")
                                           + (f", 버린 사진 {dl.frames_dropped}" if dl.frames_dropped else "") + ")")
            slow = f", 주 루프 멈춤 {self.slow_steps}회 (가장 긴 것 {self.slowest_step:.2f}초)" if self.slow_steps else ""
            log.info("끝: 자율주행 %d회, 수동 전환 %d회, 예측 %d장%s%s", logic.starts, logic.takeovers,
                     self.predictor.count if self.predictor is not None else 0, slow, where)
