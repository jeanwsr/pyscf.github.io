# Threading and BLAS settings

PySCF uses OpenMP threads in its C and C++ code (integral evaluation, Fock
matrix construction, grid integration, etc.) and calls BLAS/LAPACK from Python
through NumPy/SciPy, as well as from C code. This page summarizes how to set the
number of threads and what to expect from the different installation methods.

## Basic rules

- PySCF performs its own parallelization with OpenMP. BLAS calls that occur
  inside an OpenMP parallel region should be single-threaded; otherwise the
  BLAS threads and the OpenMP threads compete for the same CPU cores
  (oversubscription).
- `lib.num_threads(n)` controls only the OpenMP runtime linked into PySCF's C
  extensions (normally `libgomp`). It does not change the thread pool of
  OpenBLAS/MKL used by NumPy, SciPy, or by PySCF C code linked to a shared BLAS
  library.
- Most BLAS libraries read their thread environment variables once, when the
  shared library is loaded. Set them in the shell before starting Python, not
  with `os.environ[...]` after importing NumPy.
- The best thread count is usually the number of **physical** CPU cores. Using
  all logical (SMT/hyper-threading) CPUs often gives little or negative speedup
  for numerical kernels, and leaving some cores free may be faster.

## Setting the thread count

Before launching Python, set `OMP_NUM_THREADS` and the variable for the BLAS
library in use:

```bash
# OpenBLAS (pthreads or OpenMP builds)
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8

# Intel MKL
export MKL_NUM_THREADS=8

# BLIS
export BLIS_NUM_THREADS=8

# macOS Accelerate
export VECLIB_MAXIMUM_THREADS=8
```

Inside a script, use

```python
from pyscf import lib
lib.num_threads(8)            # set PySCF's OpenMP threads for the rest of the process
with lib.with_omp_threads(2): # temporarily limit OpenMP threads
    ...
```

Note that `lib.num_threads` also updates the OpenMP runtime used by an
OpenMP-built OpenBLAS, so in that case it changes the BLAS thread count too.
It has no effect on an OpenBLAS built with pthreads.

## Behavior by installation method

### pip wheel

The PySCF wheel bundles its own **single-threaded** OpenBLAS for the C
extensions, so BLAS calls inside PySCF's OpenMP loops stay serial. NumPy and
SciPy wheels bundle their own multi-threaded OpenBLAS libraries, which are
separate from PySCF's copy.

The thread count of the NumPy/SciPy BLAS pools must be given through
`OPENBLAS_NUM_THREADS`. For PySCF's own OpenMP threads, either `lib.num_threads`
in the script or `OMP_NUM_THREADS` in the environment works; `lib.num_threads`
is recommended because it can also be changed at runtime:

```python
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '8')  # must be set before importing numpy/scipy

from pyscf import gto, scf, lib
lib.num_threads(8)
```

or, in the shell:

```bash
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
python scf.py
```

With these settings PySCF's C loops use 8 OpenMP threads and NumPy/SciPy use 8
BLAS threads. Note that `lib.num_threads(8)` does not affect the NumPy/SciPy
BLAS pools; `OPENBLAS_NUM_THREADS` is still required for them. Also,
`OPENBLAS_NUM_THREADS` must be set before the OpenBLAS library is loaded, so
setting it via `os.environ` after importing NumPy/SciPy has no effect.

OpenBLAS built with pthreads keeps its workers spinning briefly after each BLAS
call before they go to sleep (`OPENBLAS_THREAD_TIMEOUT`, default 28, about 90 ms).
When NumPy and SciPy both carry such pools and many short BLAS calls are
interleaved with OpenMP work, the spinning workers can keep the CPU
oversubscribed; see [pyscf#3011](https://github.com/pyscf/pyscf/discussions/3011).
Set

```bash
export OPENBLAS_THREAD_TIMEOUT=22
```

(or a smaller value, down to 4) to reduce the spin time. This variable must be
exported in the shell before starting Python (it is read when the OpenBLAS
library is loaded). When running many processes on shared resources (e.g., a
pytest-xdist session or several jobs on one node), combining it with
`OMP_WAIT_POLICY=passive` also avoids OpenMP workers spinning; this can reduce
CPU usage at the cost of some wake-up latency, so it is not needed for a
single dedicated run.

### conda-forge

Conda-forge installs a single shared OpenBLAS that is used by PySCF, NumPy, and
SciPy. Two OpenBLAS variants are available:

- **pthreads** (the default chosen by the solver): its thread count is read
  from the environment when the library is initialized, and `lib.num_threads`
  cannot change it. Calls to BLAS from inside PySCF's OpenMP loops also spawn
  their own threads, so the CPU usage can exceed the requested thread count
  ([pyscf#2533](https://github.com/pyscf/pyscf/issues/2533)). When using this
  variant, set `OPENBLAS_NUM_THREADS` in the shell before launching Python (for
  example `OPENBLAS_NUM_THREADS=1` to keep BLAS serial inside PySCF, or the
  same value as `OMP_NUM_THREADS`), accepting that NumPy/SciPy then use that
  count too.
- **openmp** (recommended): the OpenBLAS library uses the same OpenMP runtime
  as PySCF, follows `lib.num_threads`, and automatically runs BLAS serially
  inside OpenMP parallel regions. Install it with
  ```bash
  conda install -c conda-forge "libopenblas=*=openmp*"
  ```
  or create the environment with these constraints from the start:
  ```bash
  conda create -n pyscf-env -c conda-forge python=3.12 pyscf "libopenblas=*=openmp*"
  ```
  With the OpenMP variant, `OMP_NUM_THREADS` and `lib.num_threads(n)` control
  both PySCF and BLAS threads.

The `pyscf` conda channel builds with Intel MKL instead, which also offers
proper thread control and nested-call behavior.

### Source build

The behavior depends on the BLAS library PySCF is linked against (see
[Using optimized BLAS](install.md)):

- **Intel MKL**, sequential BLAS, or **OpenMP OpenBLAS** (recommended when
  linking OpenBLAS): works well with `OMP_NUM_THREADS` and `lib.num_threads`.
  Prefer the sequential MKL layer (`-DBLA_VENDOR=Intel10_64lp_seq` or
  `libmkl_sequential`). If a threaded MKL layer is used (`mkl_intel_thread`,
  `mkl_gnu_thread`, `mkl_tbb_thread`), it must share the same OpenMP runtime
  as PySCF (e.g. `mkl_gnu_thread` with `libgomp`, or `libiomp5` throughout),
  otherwise MKL cannot see that the call is inside an OpenMP parallel region
  and may spawn its own threads inside each PySCF OpenMP thread, causing
  oversubscription.
- **pthreads OpenBLAS** (often the `OpenBLAS` found by CMake on many systems)
  is not recommended for PySCF: its threads are not controlled by
  `lib.num_threads` and calls from inside OpenMP loops can oversubscribe the
  CPU. Prefer an OpenMP build of OpenBLAS or MKL. If pthread OpenBLAS must be
  used, set `OPENBLAS_NUM_THREADS=1` (or the same value as `OMP_NUM_THREADS`)
  in the shell before launching Python; PySCF only emits a warning at import
  time because changing the environment after the library is loaded has no
  effect.

## Quick reference

| Installation | BLAS pool(s) | Recommended environment | `lib.num_threads` controls |
|---|---|---|---|
| pip wheel | PySCF single-thread; NumPy/SciPy separate pthread OpenBLAS | `lib.num_threads(N)` (or `OMP_NUM_THREADS=N`) and `OPENBLAS_NUM_THREADS=N`, optionally `OPENBLAS_THREAD_TIMEOUT=22` | PySCF OpenMP only |
| conda-forge, openblas openmp | one shared OpenMP OpenBLAS | `OMP_NUM_THREADS=N` | PySCF and OpenBLAS |
| conda-forge, openblas pthreads (default) | one shared pthread OpenBLAS | `OMP_NUM_THREADS=N OPENBLAS_NUM_THREADS=N` (or `OPENBLAS_NUM_THREADS=1`) | PySCF OpenMP only |
| conda `-c pyscf` | MKL | `OMP_NUM_THREADS=N MKL_NUM_THREADS=N` | PySCF OpenMP and MKL |
| source + MKL / sequential / OpenMP OpenBLAS (recommended) | depends on the linked library | `OMP_NUM_THREADS=N` | PySCF and BLAS if shared OpenMP |
| source + pthread OpenBLAS (not recommended) | pthread OpenBLAS | `OMP_NUM_THREADS=N OPENBLAS_NUM_THREADS=1` (or `=N`) | PySCF OpenMP only |

## Diagnosing oversubscription

If the observed CPU usage of a process is much higher than `N x 100%` (for
example, close to the number of logical CPUs when only 4 threads were
requested), or if `lib.num_threads(4)` does not reduce CPU usage:

- Check the number of threads of a running process with `ps -o nlwp -p <pid>`
  or `top -H -p <pid>`.
- For conda-forge, check the installed OpenBLAS variant with
  `conda list | grep openblas`; switch to the `openmp` build if it shows
  `pthreads`.
- For NumPy/SciPy OpenBLAS pools, inspect which BLAS libraries are loaded, e.g.
  `grep -i blas /proc/<pid>/maps`, and make sure `OPENBLAS_NUM_THREADS` was
  exported before Python started.
