"""The native echo canceller (board/rsp-aec.cc) in the capture path of board/rsp-stt.py.

rsp-aec itself is an ARM program built by newos/cross/build-aec.sh; here a stand-in with the
same interface (raw 8-channel capture on stdin, cleaned capture on stdout) checks how the
service uses it: what reaches ODAS, what a recording keeps, and what happens without it.
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import BOARD_DIR, NEWOS_DIR

CH, BLOCK = 8, 480                      # 30 ms blocks of 8 channels S32
BYTES = BLOCK * CH * 4
N_BLOCKS = 40


def _capture(blocks: int = N_BLOCKS) -> bytes:
    """1.2 s by default: microphones carry a ramp, the loopback plays during blocks 10-19 only."""
    a = np.zeros((blocks * BLOCK, CH), dtype="<i4")
    a[:, :6] = (np.arange(len(a))[:, None] * 1000 + np.arange(6) * 7) % 2**30
    play = slice(10 * BLOCK, 20 * BLOCK)
    a[play, 6] = a[play, 7] = (np.sin(np.arange(10 * BLOCK) / 5.0) * 2**27).astype("<i4")
    return a.tobytes()


# stand-in: microphones negated (so its work is visible), loopback untouched
FAKE_AEC = """#!/usr/bin/env python3
import sys, numpy as np
open(sys.argv[0] + ".args", "w").write(" ".join(sys.argv[1:]))
while True:
    raw = sys.stdin.buffer.read(160 * 8 * 4)
    if len(raw) < 160 * 8 * 4:
        break
    a = np.frombuffer(raw, dtype="<i4").reshape(-1, 8).copy()
    a[:, :6] = -a[:, :6]
    sys.stdout.buffer.write(a.tobytes()); sys.stdout.buffer.flush()
"""


def _run(tmp_path: Path, env: dict[str, str], record: bool = False, blocks: int = N_BLOCKS,
         before: str = "") -> tuple[bytes, str, Path]:
    """Run capture_to on the scripted capture; returns (what ODAS was fed, the log, rec dir).
    before: code run in the service's process just before the capture starts."""
    run_dir, rec_dir, bin_dir = tmp_path / "run", tmp_path / "rec", tmp_path / "bin"
    for d in (run_dir, rec_dir, bin_dir):
        d.mkdir()
    (tmp_path / "capture.raw").write_bytes(_capture(blocks))
    arecord = bin_dir / "arecord"
    arecord.write_text(f"#!/bin/sh\ncat {tmp_path / 'capture.raw'}\n", encoding="utf-8")
    arecord.chmod(0o755)
    fifo, fed = run_dir / "raw.fifo", tmp_path / "fed.raw"
    os.mkfifo(fifo)
    if record:
        (run_dir / "record.req").write_text("0.3 take\n", encoding="utf-8")
    child = (
        "import importlib.util, os, sys, threading\n"
        f"spec = importlib.util.spec_from_file_location('rsp_stt_c', {str(BOARD_DIR / 'rsp-stt.py')!r})\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        "def drain():\n"
        f"    with open({str(fifo)!r}, 'rb', buffering=0) as f, open({str(fed)!r}, 'wb') as o:\n"
        "        while True:\n"
        "            b = f.read(65536)\n"
        "            if not b: break\n"
        "            o.write(b); o.flush()\n"
        "t = threading.Thread(target=drain); t.start()\n"
        "real_exit = os._exit\n"
        "def leave(code):\n"
        "    played = sum(1 for b in m.PLAYED.blocks if b is not None)\n"
        "    print('PLAYED_BLOCKS=%d PLAYBACK_SEEN=%d' % (played, m.PLAYBACK[0] > 0), file=sys.stderr, flush=True)\n"
        # Every writer is done by now except, in mic mode, the tee from the canceller to the FIFO:
        # let it finish, then close this process's write ends of the FIFO, so drain() reads what
        # is left and then the end, instead of waiting out its 5 s for an end that never comes.
        "    for other in threading.enumerate():\n"
        "        if 'tee_to_odas' in other.name:\n"
        "            other.join(5)\n"
        "    import fcntl, stat\n"
        f"    st = os.stat({str(fifo)!r})\n"
        "    for fd in range(3, 1024):\n"
        "        try:\n"
        "            mine = os.fstat(fd)\n"
        "            if ((mine.st_dev, mine.st_ino) == (st.st_dev, st.st_ino) and stat.S_ISFIFO(mine.st_mode)\n"
        "                    and fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE == os.O_WRONLY):\n"
        "                os.close(fd)\n"
        "        except OSError:\n"
        "            pass\n"
        "    t.join(5)\n"
        "    print('MIC_BYTES=%d' % len(m.MIC.buf), file=sys.stderr, flush=True)\n"
        "    if m.ARRAY_TAP is not None:\n"
        "        print('ARRAY_CLIENTS=%d' % len(m.ARRAY_TAP.clients), file=sys.stderr, flush=True)\n"
        "    real_exit(code)\n"
        "m.os._exit = leave\n"
        + before +
        f"m.capture_to({str(fifo)!r})\n"
    )
    full_env = dict(os.environ, PATH=f"{bin_dir}:{os.environ.get('PATH', '')}",
                    STT_RUN_DIR=str(run_dir), STT_REC_DIR=str(rec_dir), **env)
    res = subprocess.run([sys.executable, "-B", "-c", child], env=full_env, capture_output=True, text=True,
                         timeout=30, check=False)
    assert res.returncode == 1, res.stderr                 # the scripted capture ended
    return fed.read_bytes(), res.stdout + res.stderr, rec_dir


def _fake(tmp_path: Path) -> Path:
    exe = tmp_path / "rsp-aec"
    exe.write_text(FAKE_AEC, encoding="utf-8")
    exe.chmod(0o755)
    return exe


def test_capture_goes_to_odas_through_the_native_canceller(tmp_path: Path) -> None:
    fed, log, _ = _run(tmp_path, {"STT_AEC_BIN": str(_fake(tmp_path))})
    want = np.frombuffer(_capture(), dtype="<i4").reshape(-1, CH).copy()
    want[:, :6] = -want[:, :6]
    got = np.frombuffer(fed, dtype="<i4").reshape(-1, CH)
    assert len(got) == len(want), "every captured block must come out again"
    assert np.array_equal(got, want)
    assert "rsp-aec" in log, "the log must say which canceller runs"


def test_in_mic_mode_odas_is_fed_the_same_sound_and_the_microphone_is_kept_aside(tmp_path: Path) -> None:
    """Mic mode taps the canceller's output on its way to ODAS; ODAS must not notice."""
    fed, log, _ = _run(tmp_path, {"STT_AEC_BIN": str(_fake(tmp_path)), "STT_SOURCE": "odas", "STT_ODAS_MODE": "mic"})
    want = np.frombuffer(_capture(), dtype="<i4").reshape(-1, CH).copy()
    want[:, :6] = -want[:, :6]
    got = np.frombuffer(fed, dtype="<i4").reshape(-1, CH)
    assert len(got) == len(want) and np.array_equal(got, want)
    kept = int(log.split("MIC_BYTES=")[1].split()[0])
    assert kept == len(want) * 2, "microphone 0 of every block, as 16-bit mono"


def test_in_mic_mode_a_stalled_array_tap_client_changes_nothing_for_odas_or_the_microphone(tmp_path: Path) -> None:
    """The array tap (STT_ARRAY_TAP) is served last: a client that never reads, connected all
    through 3 s of capture until the tap closes it, neither holds up nor alters ODAS's feed or
    the microphone kept for the assistant."""
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    stalled = (
        "import socket, time\n"
        "stalled = socket.socket()\n"
        "stalled.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)\n"
        f"stalled.connect(('127.0.0.1', {port}))\n"
        "for _ in range(500):\n"
        "    if m.ARRAY_TAP.clients: break\n"
        "    time.sleep(0.01)\n"
        "print('ARRAY_CONNECTED=%d' % len(m.ARRAY_TAP.clients), file=sys.stderr, flush=True)\n"
    )
    fed, log, _ = _run(tmp_path, {"STT_AEC_BIN": str(_fake(tmp_path)), "STT_SOURCE": "odas", "STT_ODAS_MODE": "mic",
                                  "STT_ARRAY_TAP": f"127.0.0.1:{port}"}, blocks=100, before=stalled)
    want = np.frombuffer(_capture(100), dtype="<i4").reshape(-1, CH).copy()
    want[:, :6] = -want[:, :6]
    got = np.frombuffer(fed, dtype="<i4").reshape(-1, CH)
    assert len(got) == len(want) and np.array_equal(got, want), "ODAS gets every block unchanged"
    assert int(log.split("MIC_BYTES=")[1].split()[0]) == len(want) * 2, "the microphone of every block"
    assert "ARRAY_CONNECTED=1" in log
    assert "array tap: client dropped (behind)" in log and "ARRAY_CLIENTS=0" in log


def test_recordings_keep_the_capture_as_the_microphones_heard_it(tmp_path: Path) -> None:
    """A recording is evidence for later analysis: it must not be the cleaned signal."""
    _, _, rec_dir = _run(tmp_path, {"STT_AEC_BIN": str(_fake(tmp_path))}, record=True)
    takes = list(rec_dir.glob("*-take.raw"))
    assert len(takes) == 1
    raw = _capture()
    data = takes[0].read_bytes()
    assert len(data) == 10 * BYTES
    assert data in raw, "the recording is a piece of the untouched capture"


def test_the_service_still_knows_what_the_speaker_played(tmp_path: Path) -> None:
    """Recognising its own voice in an utterance needs the played signal, whoever cancels."""
    _, log, _ = _run(tmp_path, {"STT_AEC_BIN": str(_fake(tmp_path))})
    assert "PLAYBACK_SEEN=1" in log
    played = int(log.split("PLAYED_BLOCKS=")[1].split()[0])
    assert 10 <= played <= 22, f"10 blocks were played (plus the hold after): {played}"


def test_canceller_options_are_passed_on(tmp_path: Path) -> None:
    exe = _fake(tmp_path)
    _run(tmp_path, {"STT_AEC_BIN": str(exe), "STT_AEC_ARGS": "--gentle 4"})
    assert Path(str(exe) + ".args").read_text() == "--gentle 4"


def test_without_the_native_canceller_the_built_in_one_is_used(tmp_path: Path) -> None:
    pytest.importorskip("ctypes.util")
    import ctypes.util
    if ctypes.util.find_library("speexdsp") is None:
        pytest.skip("libspeexdsp not installed: the built-in canceller cannot run on this host")
    fed, log, _ = _run(tmp_path, {"STT_AEC_BIN": str(tmp_path / "missing")})
    got = np.frombuffer(fed, dtype="<i4").reshape(-1, CH)
    raw = np.frombuffer(_capture(), dtype="<i4").reshape(-1, CH)
    assert len(got) == len(raw)
    assert np.array_equal(got[: 9 * BLOCK], raw[: 9 * BLOCK]), "idle capture passes untouched"
    assert "built-in" in log


def test_echo_cancellation_off_feeds_odas_the_capture_unchanged(tmp_path: Path) -> None:
    fed, _, _ = _run(tmp_path, {"STT_AEC_BIN": str(_fake(tmp_path)), "STT_AEC": "0"})
    assert fed == _capture()


def test_a_canceller_that_dies_stops_the_service_instead_of_starving_odas(tmp_path: Path) -> None:
    exe = tmp_path / "rsp-aec"
    exe.write_text("#!/bin/sh\nhead -c 30720 >/dev/null\nexit 3\n", encoding="utf-8")
    exe.chmod(0o755)
    _, log, _ = _run(tmp_path, {"STT_AEC_BIN": str(exe)})        # _run asserts exit code 1
    assert "rsp-aec ended" in log


# --- the build and the image ---


def test_the_image_installs_the_canceller_where_the_service_looks_for_it() -> None:
    script = (NEWOS_DIR / "mk-sd-image.sh").read_text(encoding="utf-8")
    assert "cross/out/rsp-aec" in script and "/opt/rsp-stt/rsp-aec" in script
    stt = (BOARD_DIR / "rsp-stt.py").read_text(encoding="utf-8")
    assert '"/opt/rsp-stt/rsp-aec"' in stt


def test_the_build_pins_the_library_source_and_enables_neon() -> None:
    build = (NEWOS_DIR / "cross" / "build-aec.sh").read_text(encoding="utf-8")
    assert "sha256sum -c" in build, "the downloaded source must be checked"
    assert "-Dneon=yes" in build, "Debian's build of this library has NEON off; ours must not"
    assert "/board/rsp-aec.cc" in build
    docker = (NEWOS_DIR / "cross" / "Dockerfile").read_text(encoding="utf-8")
    for pkg in ("meson", "libspeexdsp-dev:armhf"):
        assert pkg in docker


# --- the program itself, built for this machine without the AEC3 engine ---

import ctypes.util
import shutil

RATE = 16000
DELAY = 64                              # samples rsp-aec holds the microphones back


@pytest.fixture(scope="session")
def rsp_aec(tmp_path_factory) -> Path:
    if shutil.which("g++") is None:
        pytest.skip("no g++: rsp-aec cannot be built on this host")
    if ctypes.util.find_library("speexdsp") is None:
        pytest.skip("libspeexdsp not installed: rsp-aec cannot be linked on this host")
    exe = tmp_path_factory.mktemp("rsp-aec") / "rsp-aec"
    res = subprocess.run(["g++", "-O2", "-DRSP_AEC_NO_AEC3", "-o", str(exe), str(BOARD_DIR / "rsp-aec.cc"),
                          "-l:libspeexdsp.so.1"], capture_output=True, text=True, timeout=120, check=False)
    assert res.returncode == 0, res.stderr
    return exe


def _through(exe: Path, a: np.ndarray, *args: str) -> np.ndarray:
    res = subprocess.run([str(exe), *args], input=a.astype("<i4").tobytes(), capture_output=True, timeout=60, check=False)
    assert res.returncode == 0, res.stderr.decode()
    return np.frombuffer(res.stdout, dtype="<i4").reshape(-1, CH)


def _tone(hz: float, seconds: float = 2.0, level: float = 0.1) -> np.ndarray:
    return np.sin(2 * np.pi * hz * np.arange(int(seconds * RATE)) / RATE) * level * 2**31


def _level_db(x: np.ndarray) -> float:
    return 20 * np.log10(np.sqrt((x.astype(np.float64) ** 2).mean()) + 1e-9)


def _mics(signal: np.ndarray) -> np.ndarray:
    a = np.zeros((len(signal), CH), dtype=np.int64)
    a[:, :6] = np.round(signal)[:, None]
    return a


@pytest.mark.parametrize("hz,low,high", [(50, -60, -28), (60, -60, -22), (300, -0.5, 0.1), (1000, -0.1, 0.1), (4000, -0.1, 0.1)])
def test_hum_below_the_voice_is_removed_and_the_voice_is_not(rsp_aec: Path, hz: float, low: float, high: float) -> None:
    """Fourth-order Butterworth at 120 Hz: 24 dB down an octave below, flat from 300 Hz up."""
    a = _mics(_tone(hz))
    out = _through(rsp_aec, a)
    late = slice(RATE, 2 * RATE - 160)
    change = _level_db(out[late, 2]) - _level_db(a[late, 2])
    assert low <= change <= high, f"{hz} Hz changed by {change:.1f} dB"


def test_without_filter_or_playback_the_microphones_come_out_as_they_went_in_4_ms_later(rsp_aec: Path) -> None:
    rng = np.random.default_rng(1)
    a = np.zeros((RATE, CH), dtype=np.int64)
    a[:, :6] = rng.integers(-2**30, 2**30, (RATE, 6))
    a[:, 6:] = rng.integers(-3, 4, (RATE, 2)) * 4096           # the idle loopback's noise
    for engine in ("speex", "none"):
        out = _through(rsp_aec, a, "--engine", engine, "--highpass", "0")
        n = len(out)                     # whole blocks only: 16 ms for speex, 10 ms otherwise
        assert len(a) - 256 < n <= len(a), engine
        assert np.array_equal(out[DELAY:, :6], a[:n - DELAY, :6]), engine
        assert np.array_equal(out[:, 6:], a[:n, 6:]), "the loopback channels pass through"


def test_gain_raises_the_microphones_and_leaves_the_loopback(rsp_aec: Path) -> None:
    """The converters run 10 dB lower so the speaker cannot clip them; --gain restores the level."""
    a = _mics(_tone(1000, level=0.05))
    a[:, 6] = a[:, 7] = np.round(_tone(700, level=0.02))
    out = _through(rsp_aec, a, "--engine", "none", "--highpass", "0", "--gain", "10")
    late = slice(RATE, 2 * RATE - 160)
    assert abs(_level_db(out[late, 3]) - _level_db(a[late, 3]) - 10) < 0.05
    assert np.array_equal(out[:, 6:], a[:len(out), 6:])


def test_gain_saturates_instead_of_wrapping_round(rsp_aec: Path) -> None:
    a = _mics(_tone(1000, level=0.6))
    out = _through(rsp_aec, a, "--engine", "none", "--highpass", "0", "--gain", "10")
    assert out[:, 0].max() == 2**31 - 1 and out[:, 0].min() == -2**31


def test_the_loopback_channels_are_never_filtered(rsp_aec: Path) -> None:
    a = _mics(_tone(60))
    a[:, 6] = a[:, 7] = np.round(_tone(60, level=0.02))
    out = _through(rsp_aec, a, "--engine", "none")
    assert np.array_equal(out[:, 6:], a[:, 6:])


def test_the_speex_engine_removes_the_speaker_from_the_microphones(rsp_aec: Path) -> None:
    """Same synthetic room as the built-in canceller's test: a known echo of a known signal."""
    rng = np.random.default_rng(3)
    n = 12 * RATE
    x = rng.standard_normal(n)
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / RATE)
    spec[(f < 300) | (f > 3500)] = 0
    ref = np.fft.irfft(spec, n)
    ref = ref / np.abs(ref).max() * 0.04
    h = np.zeros(400)
    h[12], h[19], h[43], h[132] = 1.0, 0.5, -0.3, 0.15
    echo = np.convolve(ref, h)[:n] * 6.0
    a = _mics(echo * 2**31)
    a[:, 6] = a[:, 7] = np.round(ref * 2**31)
    out = _through(rsp_aec, a, "--engine", "speex", "--highpass", "0")
    late = slice(8 * RATE, 11 * RATE)
    removed = _level_db(a[late, 0]) - _level_db(out[late, 0])
    assert removed > 12, f"only {removed:.1f} dB of the echo removed"


def test_replay_feeds_a_recording_to_odas_through_the_same_canceller(rsp_stt_loader, tmp_path: Path) -> None:
    """A recording holds the raw capture. Replayed, it must reach ODAS as it would have live:
    filtered and with the speaker removed, or a take proves nothing about the live service."""
    import threading

    stt = rsp_stt_loader(env={"STT_AEC_BIN": str(_fake(tmp_path))})
    take = tmp_path / "take.raw"
    take.write_bytes(_capture())
    fifo = tmp_path / "raw.fifo"
    os.mkfifo(fifo)
    got: list[bytes] = []
    reader = threading.Thread(target=lambda: got.append(open(fifo, "rb").read()))
    reader.start()
    stt.replay_to(str(fifo), str(take))
    reader.join(20)
    assert not reader.is_alive(), "ODAS must see the end of the recording"
    want = np.frombuffer(_capture(), dtype="<i4").reshape(-1, CH).copy()
    want[:, :6] = -want[:, :6]
    assert np.array_equal(np.frombuffer(got[0], dtype="<i4").reshape(-1, CH), want)


def test_when_odas_stalls_the_microphone_tap_says_how_much_sound_it_let_go(rsp_stt_loader, tmp_path: Path) -> None:
    """The tap keeps four seconds. What it drops must be whole frames and counted, or every
    later utterance is matched against the wrong moment of what the speaker played."""
    stt = rsp_stt_loader(env={"STT_AEC_BIN": str(_fake(tmp_path))})
    tap = stt.MicTap()
    frame = np.zeros((480, 8), dtype="<i4").tobytes()
    for _ in range(200):                                   # six seconds, nobody taking
        tap.put(frame)
    kept = len(tap.buf) // 2 // 480
    assert len(tap.buf) % (480 * 2) == 0, "whole frames only"
    assert kept < 200
    assert tap.skipped() == 200 - kept, "every frame is either kept or counted as skipped"
    assert tap.skipped() == 0, "and counted once"
