"""Run pytest in CI and repeat every failure as a GitHub annotation, which can be read without access to the job log.

Usage: python tools/ci_pytest.py <pytest arguments>
"""
import sys

import pytest


class Annotate:
    count = 0

    def pytest_runtest_logreport(self, report):
        if report.failed and self.count < 9:  # GitHub keeps ten annotations for each step
            self.count += 1
            text = str(report.longrepr)[-1500:].replace("%", "%25").replace("\r", "").replace("\n", "%0A")
            print(f"\n::error title={report.nodeid.replace(',', ' ').replace('::', ' ')}::{text}", flush=True)


if __name__ == "__main__":
    sys.exit(pytest.main(sys.argv[1:], plugins=[Annotate()]))
