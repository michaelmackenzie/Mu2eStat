"""Location of Mu2eEvtAna's Systematics.hh: environment variables, then the sibling-clone layouts."""
import os
import tempfile
import unittest
from unittest import mock

from mu2ecombine import inputs

ENUM = "enum Sys_t { kScaleUp = 1, kScaleDown = 2, kResUp = 3, kResDown = 4 };\n"


class SystematicsHeaderTest(unittest.TestCase):
    def setUp(self):
        self._saved = inputs._systematics
        inputs._systematics = None

    def tearDown(self):
        inputs._systematics = self._saved

    def test_env_file_and_dir(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "inc"))
            header = os.path.join(d, "inc", "Systematics.hh")
            with open(header, "w") as f:
                f.write(ENUM)
            with mock.patch.dict(os.environ, {"MU2E_SYSTEMATICS_HEADER": header}, clear=False):
                self.assertEqual(inputs.systematics_header(), header)
                self.assertEqual(inputs.mu2eevtana_systematics()["Scale"], (1, 2))
            inputs._systematics = None
            env = {k: v for k, v in os.environ.items() if k != "MU2E_SYSTEMATICS_HEADER"}
            env["MU2EEVTANA_DIR"] = d
            with mock.patch.dict(os.environ, env, clear=True):
                self.assertEqual(inputs.systematics_header(), header)
                self.assertEqual(inputs.mu2eevtana_systematics()["Res"], (3, 4))

    def test_not_found_names_candidates(self):
        env = {k: v for k, v in os.environ.items() if k not in ("MU2E_SYSTEMATICS_HEADER", "MU2EEVTANA_DIR")}
        env["MU2E_SYSTEMATICS_HEADER"] = "/nonexistent/Systematics.hh"
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(inputs, "systematics_header_candidates", return_value=["/nonexistent/Systematics.hh"]):
            with self.assertRaises(inputs.InputError) as cm:
                inputs.mu2eevtana_systematics()
            self.assertIn("MU2EEVTANA_DIR", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
