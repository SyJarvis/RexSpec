#!/usr/bin/env python
from __future__ import annotations

import importlib.metadata
import unittest

import rexspec


class VersionTest(unittest.TestCase):
    def test_package_version_matches_installed_metadata(self) -> None:
        self.assertEqual(rexspec.__version__, importlib.metadata.version("rexspec"))


if __name__ == "__main__":
    unittest.main()
