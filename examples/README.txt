Examples
========

Short, runnable examples showing how to use the PAM library, step by step.

Each example is a plain Python file split into cells with ``# %%`` markers: run it cell by
cell in VS Code or Jupyter, or as a script. The documentation site renders them with their
figures and offers them as downloadable notebooks.

Generic data (anisotropy coefficients, LUT grids, BioSNICAR emulators) come with ``pam``
(``pam.data``). Camera and site data come from the Zongo example dataset, outside the
repository: ``pam.datasets.zongo()`` finds it in the folder given by the ``PAM_ZONGO_DATA``
environment variable. The examples using it say so in their header.
