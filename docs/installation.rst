Installation
============

From PyPI
---------

.. code-block:: bash

   pip install sgtlearn

Binary wheels are published for CPython 3.11–3.14 on Linux, macOS, and Windows
(x86_64 and arm64); no C++ compiler is required.

Optional extras
^^^^^^^^^^^^^^^

- **Hyperparameter tuning** (Optuna suggestions via :doc:`api/tune`; not
  required for ordinary estimator fitting or scikit-learn grid/randomized
  search):

  .. code-block:: bash

     pip install "sgtlearn[tune]"

- **Documentation** (Sphinx, Furo theme, MyST, and notebook rendering):

  .. code-block:: bash

     pip install "sgtlearn[docs]"

See :doc:`tutorials/hyperparameter-tuning` for usage with ``suggest_params``.

Requirements
------------

- Python ≥ 3.11
- ``numpy`` ≥ 1.20
- ``scikit-learn`` ≥ 1.9
- ``joblib`` ≥ 1.2
- ``matplotlib`` ≥ 3.10.9 (plotting)

Developer setup (build from source)
-----------------------------------

Use a project-local virtual environment to isolate Python and build tools.

uv (recommended)
^^^^^^^^^^^^^^^^

.. code-block:: bash

   uv sync --all-extras
   source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip + venv (editable)
^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   python3 -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -U pip
   pip install -e ".[dev]"

The editable install compiles the C++ extensions via ``scikit-build-core`` and
installs ``sgtlearn`` plus its native modules into ``.venv``.

.. warning::

   **Anaconda users:** do not create the venv from an Anaconda Python. Anaconda
   ships an older ``libstdc++.so.6`` than recent system compilers (gcc ≥ 13),
   which can cause ``ImportError: GLIBCXX_3.4.NN not found`` at import time.
   Use a non-Anaconda Python (e.g. ``uv venv --python 3.12 .venv``, ``pyenv``,
   or the system ``python3``).

Build workflow (scikit-build-core + CMake)
------------------------------------------

``pip install .`` runs the following steps:

1. ``pyproject.toml`` selects ``scikit_build_core.build`` as the build backend.
2. CMake configures from ``cpp/CMakeLists.txt``.
3. Each file in ``cpp/bindings/*.cpp`` compiles into one pybind11 module target.
4. ``pybind11-stubgen`` generates a matching ``.pyi`` stub on a best-effort
   basis and installs it alongside the compiled module.
