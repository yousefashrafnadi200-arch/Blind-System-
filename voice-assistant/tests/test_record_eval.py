import wave
from pathlib import Path
from unittest import mock

import numpy as np
import tempfile, unittest

import record_eval as r


def fake_capture_factory(interrupt_on=None):
    calls = {"n": 0}

    def fake(seconds, device=None, show_meter=True):
        calls["n"] += 1
        t = np.arange(int(seconds * r.SAMPLE_RATE)) / r.SAMPLE_RATE
        a = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        if interrupt_on == calls["n"]:
            return a[: len(a) // 3], True  # partial buffer on Ctrl+C
        return a, False
    return fake


def info(p):
    with wave.open(str(p)) as w:
        return w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes() / w.getframerate()


class T(unittest.TestCase):
    def test_positives(self):
        tmp_path = Path(tempfile.mkdtemp())
        with mock.patch.object(r, "capture", fake_capture_factory()):
            r.run_positives(tmp_path / "quiet", 3, 2.5, 1, False, input_fn=lambda p: "")
        for n in ("01", "02", "03"):
            self.assertEqual(info(tmp_path / "quiet/positive" / f"{n}.wav"), (16000, 1, 2, 2.5))


    def test_positives_quit(self):
        tmp_path = Path(tempfile.mkdtemp())
        answers = iter(["", "q"])
        with mock.patch.object(r, "capture", fake_capture_factory()):
            n = r.run_positives(tmp_path / "e", 5, 1.0, 1, False, input_fn=lambda p: next(answers))
        self.assertEqual(n,1); self.assertFalse((tmp_path / "e/positive/02.wav").exists())


    def test_negatives_chunks(self):
        tmp_path = Path(tempfile.mkdtemp())
        with mock.patch.object(r, "capture", fake_capture_factory()):
            r.run_negatives(tmp_path / "e", 0.5, 0.2, 1, False)  # 12s -> 12,12,6
        d = [info(tmp_path / f"e/negative/neg_0{i}.wav")[3] for i in (1, 2, 3)]
        self.assertEqual(d, [12.0, 12.0, 6.0])
        self.assertEqual(info(tmp_path / "e/negative/neg_01.wav")[:3], (16000, 1, 2))


    def test_negatives_ctrl_c_saves_partial(self):
        tmp_path = Path(tempfile.mkdtemp())
        with mock.patch.object(r, "capture", fake_capture_factory(interrupt_on=2)):
            n = r.run_negatives(tmp_path / "e", 0.6, 0.2, 1, False)
        self.assertEqual(n, 2)
        self.assertAlmostEqual(info(tmp_path / "e/negative/neg_02.wav")[3], 4.0, delta=0.01)
        self.assertFalse((tmp_path / "e/negative/neg_03.wav").exists())


    def test_refuse_overwrite(self):
        tmp_path = Path(tempfile.mkdtemp())
        (tmp_path / "e/positive").mkdir(parents=True)
        (tmp_path / "e/positive/01.wav").write_bytes(b"x")
        with mock.patch.object(r, "capture", fake_capture_factory()):
            with self.assertRaises(SystemExit):
                r.run_positives(tmp_path / "e", 1, 1.0, 1, False, input_fn=lambda p: "")
            r.run_positives(tmp_path / "e", 1, 1.0, 1, True, input_fn=lambda p: "")
        self.assertEqual(info(tmp_path / "e/positive/01.wav")[0], 16000)


    def test_resample_length(self):
        x = np.zeros(48000, np.float32)
        self.assertEqual(len(r.resample(x, 48000, 16000)), 16000)


if __name__ == '__main__':
    unittest.main()
