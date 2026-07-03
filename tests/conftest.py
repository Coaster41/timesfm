# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared pytest config: a `slow` marker and a `--run-slow` opt-in flag.

Slow tests (e.g. the 200M warm-start equivalence check that downloads the
released TimesFM weights) are skipped by default so the fast suite stays fast.
Run them with `pytest --run-slow`.
"""

import pytest


def pytest_addoption(parser):
  parser.addoption(
    "--run-slow",
    action="store_true",
    default=False,
    help="run tests marked @pytest.mark.slow (weight downloads, 200M models).",
  )


def pytest_configure(config):
  config.addinivalue_line(
    "markers", "slow: mark test as slow (opt in with --run-slow)."
  )


def pytest_collection_modifyitems(config, items):
  if config.getoption("--run-slow"):
    return
  skip_slow = pytest.mark.skip(reason="need --run-slow to run")
  for item in items:
    if "slow" in item.keywords:
      item.add_marker(skip_slow)
