"""Run the verifier's actual build and launch boundaries on CPU as root."""
import os
import pwd
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK / "tests"))
import verify


class ProcessContract(unittest.TestCase):
    def test_build_and_measurement_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            root.chmod(0o755)
            sub = root / "source"
            sub.mkdir()
            logs = root / "logs"
            logs.mkdir(mode=0o700)
            build = sub / "build.sh"
            build.write_text('test "$(id -un)" = agent && test -f build.sh\n')
            with patch.object(verify, "SUB", sub), patch.object(verify, "LOG", logs):
                verify.build_submission()
                build.write_text("exit 7\n")
                with self.assertRaises(verify.CandidateError):
                    verify.build_submission()
                # Exercise the real clean-process output handoff.
                cmd = ["bash", "-c", 'echo "{\\"uid\\":$(id -u)}" > "$4"', "worker"]
                got = verify.launch("candidate", cmd, True, 15)
                self.assertEqual(got["uid"], pwd.getpwnam("agent").pw_uid)
                with self.assertRaises(verify.CandidateError):
                    verify.launch("missing-candidate-result", ["true"], True, 15)
                with self.assertRaises(ValueError):
                    verify.launch("missing-control-result", ["true"], False, 15)


if __name__ == "__main__":
    if os.geteuid():
        sys.exit("Requires root and a local agent account")
    unittest.main()
