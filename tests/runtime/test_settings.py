"""Settings shared by workers, the editor and MCP clients."""
import os
import unittest
from unittest.mock import patch

import freedirector as fd
from freedirector.clients.launch import entry
from freedirector.runtime.env import EnvVar


class Settings(unittest.TestCase):
    def read_home(self):
        home = EnvVar("default", str)
        home._init("FREEDIRECTOR_HOME")
        return home.value, home.source

    @patch.dict(os.environ, {}, clear=True)
    def test_default_override_and_empty_reset(self):
        self.assertEqual(self.read_home(), ("default", "default"))
        self.assertEqual(entry()["env"], {})
        os.environ["FREEDIRECTOR_HOME"] = "/current"
        self.assertEqual(self.read_home(), ("/current", "FREEDIRECTOR_HOME"))
        self.assertEqual(entry()["env"], {"FREEDIRECTOR_HOME": "/current"})
        os.environ["FREEDIRECTOR_HOME"] = ""
        self.assertEqual(self.read_home(), ("default", "default"))

    @patch.dict(os.environ, {"FREEDIRECTOR_HOME": "/current",
                             "FREEDIRECTOR_CHAT_MODEL": "vision-model",
                             "FREEDIRECTOR_API_KEY": "dummy"}, clear=True)
    def test_editor_and_launcher_settings_do_not_expose_secrets(self):
        self.assertEqual(fd.Editor().model, "vision-model")
        self.assertEqual(entry()["env"], {"FREEDIRECTOR_HOME": "/current"})
        os.environ["FREEDIRECTOR_CHAT_MODEL"] = ""
        self.assertEqual(fd.Editor().model, "")
