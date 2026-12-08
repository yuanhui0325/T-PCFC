import subprocess
import sys
import unittest


class EntryTest(unittest.TestCase):
    def test_help(self):
        for script in [
            "train",
            "test",
            "evaluate_snr_mismatch",
            "compute_compression_ratio",
            "prepare_kitti",
            "export_attributes",
        ]:
            p = subprocess.run(
                [sys.executable, "-B", "tools/" + script + ".py", "--help"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(p.returncode, 0, p.stderr)

    def test_config_parse(self):
        for phase in [1, 2, 3]:
            p = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "tools/train.py",
                    "--config",
                    f"configs/phase{phase}.yaml",
                    "--data_root",
                    "data/kitti",
                    "--validate_args",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(p.returncode, 0, p.stderr)

    def test_cr(self):
        from tools.compute_compression_ratio import compression_ratio

        self.assertEqual(compression_ratio(1000, 10), 100)

    def test_evaluation_parse(self):
        commands = [
            [
                "tools/test.py",
                "--data_root",
                "data/kitti",
                "--checkpoint",
                "pretrained_models/user.pth",
                "--true_snr",
                "0",
                "--estimated_snr",
                "20",
                "--validate_args",
            ],
            [
                "tools/evaluate_snr_mismatch.py",
                "--data_root",
                "data/kitti",
                "--checkpoint",
                "pretrained_models/user.pth",
                "--true_snr",
                "0",
                "5",
                "--estimated_snr",
                "15",
                "20",
                "--validate_args",
            ],
            ["tools/prepare_kitti.py", "--data_root", "data/kitti", "--validate_args"],
        ]
        for command in commands:
            p = subprocess.run(
                [sys.executable, "-B"] + command, capture_output=True, text=True
            )
            self.assertEqual(p.returncode, 0, p.stderr)
