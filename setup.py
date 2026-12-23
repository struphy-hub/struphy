"""Build hook for setuptools; all project metadata is in pyproject.toml."""

import shutil

from setuptools import setup
from setuptools.command.build_py import build_py


class CleanBuildPy(build_py):
    """Empty ``build/lib`` before copying the sources.

    setuptools reuses ``build/lib`` of earlier builds and never removes files from it. A non-editable
    ``pip install .`` from a source checkout would then ship files that were deleted from ``src/`` since
    (e.g. removed kernel files, which make ``struphy compile`` fail in pyccel). Editable installs are not
    affected and are left alone, as are dry runs (which would not copy the files back).
    """

    def run(self):
        if not getattr(self, "dry_run", False) and not getattr(self, "editable_mode", False):
            shutil.rmtree(self.build_lib, ignore_errors=True)
        super().run()


setup(cmdclass={"build_py": CleanBuildPy})
