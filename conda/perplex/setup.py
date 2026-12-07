"""
Build Perple_X from source while pip installs this package.

Not really a Python package.  It exists so that the conda environment
(conda/environment.yml) can compile Perple_X automatically during
`conda env create`: pip runs after the conda packages (gfortran, make) are
installed.  It installs the
executables into the environment's bin directory with version suffixes, e.g.
build-v6.9.1, werami-v7.1.9.

Set PERPLEX_VERBOSE=1 to see the compiler output.
"""

import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

from setuptools import setup  # imported first so it provides distutils
from distutils.command.build_scripts import build_scripts  # provided by setuptools
from setuptools.dist import Distribution

# (version, source directory within the repository, makefile) - keep in step with docker/Dockerfile
VERSIONS = [
    ("6.9.1", "sources", "makefile_691"),
    ("7.1.9", "src", "makefile"),
]
PROGRAMS = ["build", "vertex", "werami", "meemum"]
URL = "https://github.com/jadconnolly/Perple_X/archive/refs/tags/v{version}.tar.gz"


def find_tool(names, env_var=None):
    """Find a tool, preferring the one in the environment being installed into.

    During `conda env create` the environment is not activated, so its bin
    directory may not be on PATH and compiler variables like FC are not set.
    """
    if env_var and os.environ.get(env_var):
        return os.environ[env_var]
    prefix_bin = Path(sys.prefix) / "bin"
    for name in names:
        candidate = prefix_bin / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    for name in names:
        found = shutil.which(name)
        if found:
            return found
    raise RuntimeError(f"Could not find any of {names} needed to build Perple_X.")


def run(cmd, cwd):
    verbose = os.environ.get("PERPLEX_VERBOSE", "0") not in ("", "0")
    print(" ".join(cmd), flush=True)
    result = subprocess.run(cmd, cwd=cwd, text=True,
                            stdout=None if verbose else subprocess.PIPE,
                            stderr=subprocess.STDOUT)
    if result.returncode != 0:
        if result.stdout:
            print(result.stdout[-20000:], file=sys.stderr)
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(cmd)}")


class BuildPerpleX(build_scripts):
    """Download and compile Perple_X, placing the executables where install_scripts expects them."""

    def run(self):
        workdir = Path(self.build_dir).parent / "perplex-src"
        workdir.mkdir(parents=True, exist_ok=True)

        fc = find_tool(["gfortran"], env_var="FC")
        make = find_tool(["make", "gmake"])
        libdir = Path(sys.prefix) / "lib"
        # link against (and find at run time) the gfortran runtime libraries in the environment
        flink = f"-L{libdir} -Wl,-rpath,{libdir}"

        # install_scripts later copies everything in build_dir into the environment's bin
        bindir = Path(self.build_dir)
        bindir.mkdir(parents=True, exist_ok=True)
        for version, srcdir, makefile in VERSIONS:
            topdir = workdir / f"Perple_X-{version}"
            if not topdir.is_dir():
                tarball = workdir / f"v{version}.tar.gz"
                print(f"downloading Perple_X v{version}", flush=True)
                urllib.request.urlretrieve(URL.format(version=version), tarball)
                with tarfile.open(tarball) as tf:
                    tf.extractall(workdir, filter="data")
                tarball.unlink()
            builddir = topdir / srcdir
            print(f"compiling Perple_X v{version}", flush=True)
            run([make, "-f", makefile, f"COMP77={fc}", f"FLINK={flink}"] + PROGRAMS, cwd=builddir)

            # copy under the versioned names (not via build_scripts.run, which
            # would try to parse the binaries as Python scripts)
            for program in PROGRAMS:
                shutil.copy2(builddir / program, bindir / f"{program}-v{version}")


class BinaryDistribution(Distribution):
    """Mark the wheel as platform specific since it contains compiled executables."""

    def has_ext_modules(self):
        return True


setup(
    cmdclass={"build_scripts": BuildPerpleX},
    distclass=BinaryDistribution,
    # placeholder so setuptools runs build_scripts; replaced by BuildPerpleX.run
    scripts=["placeholder"],
    py_modules=[],
)
