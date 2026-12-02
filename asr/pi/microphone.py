"""One owner, bounded capture and visible loss detection. No changes to system audio routing."""

import math
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
from collections import deque
from contextlib import ExitStack, contextmanager
from pathlib import Path

# 20 ms signed PCM16-LE frames. Capture also works before the ASR runtime is installed.
SAMPLE_RATE = 16_000
FRAME_SAMPLES = SAMPLE_RATE // 50
FRAME_BYTES = 2 * FRAME_SAMPLES


def backend_name(requested):
    if requested == "auto":
        return (
            "alsa"
            if sys.platform == "linux" and shutil.which("arecord")
            else "portaudio"
        )
    return requested


def list_devices(backend):
    if backend_name(backend) == "alsa":
        for flag in ("-l", "-L"):
            subprocess.run(["arecord", flag], check=True)
    else:
        import sounddevice as sd

        print(sd.query_devices())


def lock_path():
    custom = os.environ.get("MINGTU_MIC_LOCK")
    if custom:
        return Path(custom)
    directory = Path(os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir())
    uid = os.getuid() if hasattr(os, "getuid") else "user"
    return directory / f"mingtu-mic-{uid}.lock"


@contextmanager
def mic_owner():
    """A may use this same lock for the lifetime of its capture stream."""
    path = lock_path()
    with path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            handle.seek(0, 2)
            if not handle.tell():
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            acquire = lambda: msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            acquire = lambda: fcntl.flock(
                handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB
            )
        try:
            acquire()
        except OSError as exc:
            raise RuntimeError(f"麦克风锁不可用 {path}，请组长在主控释放设备后重试") from exc
        # Closing the descriptor releases the OS lock, including on process exit.
        yield path


@contextmanager
def capture(backend, device, seconds):
    """Yield exact 20 ms frames. Stop on loss, device EOF or read stall; never splice a gap."""
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("录音时长须为正数")
    limit = math.ceil(seconds * 50)
    fifo = queue.Queue(maxsize=400)  # 8 seconds at 50 frames/s
    count = 0
    error = []
    done = threading.Event()

    def put(data):
        nonlocal count
        if done.is_set():
            return
        if len(data) != FRAME_BYTES:
            error.append(f"输入帧截断，收到 {len(data)} 字节")
        else:
            try:
                fifo.put_nowait(bytes(data))
                count += 1
            except queue.Full:
                error.append("音频队列溢出，本次数据无效")
        if error or count >= limit:
            done.set()

    def frames():
        for _ in range(limit):
            if error:
                raise RuntimeError(error[0])
            try:
                data = fifo.get(timeout=2.5)
            except queue.Empty as exc:
                raise RuntimeError(
                    error[0] if error else "麦克风超过 2.5 秒未返回 PCM 帧"
                ) from exc
            if error:
                raise RuntimeError(error[0])
            yield data

    with mic_owner(), ExitStack() as stack:
        if backend_name(backend) == "portaudio":
            import sounddevice as sd

            selector = (
                int(device) if device is not None and str(device).isdigit() else device
            )
            sd.check_input_settings(
                device=selector, channels=1, samplerate=SAMPLE_RATE, dtype="int16"
            )

            def callback(data, n, timing, status):
                if status:
                    error.append(f"PortAudio 报告数据丢失: {status}")
                    done.set()
                put(data)
                if done.is_set():
                    raise sd.CallbackStop

            stack.enter_context(
                sd.RawInputStream(
                    device=selector,
                    samplerate=SAMPLE_RATE,
                    channels=1,
                    dtype="int16",
                    blocksize=FRAME_SAMPLES,
                    callback=callback,
                )
            )
        else:
            executable = shutil.which("arecord")
            if not executable:
                raise RuntimeError(
                    "未找到 arecord，可在 B 私有环境尝试 --backend portaudio"
                )
            command = [
                executable,
                "-D",
                device or "default",
                "-t",
                "raw",
                "-f",
                "S16_LE",
                "-c",
                "1",
                "-r",
                "16000",
            ]
            proc = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                stdin=subprocess.DEVNULL,
                env=dict(os.environ, LC_ALL="C"),
            )
            messages = deque(maxlen=4)

            def read_stderr():
                for line in proc.stderr:
                    msg = line.decode(errors="replace").strip()
                    messages.append(msg)
                    if "overrun" in msg.lower() or "xrun" in msg.lower():
                        error.append("ALSA 丢帧: " + msg)
                        done.set()

            def pump():
                try:
                    while not done.is_set():
                        data = proc.stdout.read(FRAME_BYTES)
                        if not data:
                            if not done.is_set():
                                error.append("ALSA 提前退出: " + " ".join(messages))
                            break
                        put(data)
                except OSError as exc:
                    if not done.is_set():
                        error.append(str(exc))
                finally:
                    done.set()

            readers = [
                threading.Thread(target=f, daemon=True) for f in (read_stderr, pump)
            ]

            def close():
                done.set()
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                for reader in readers:
                    reader.join(timeout=2)
                proc.stdout.close()
                proc.stderr.close()

            stack.callback(close)
            for reader in readers:
                reader.start()
        try:
            yield frames()
            if error:
                raise RuntimeError(error[0])
        finally:
            done.set()
