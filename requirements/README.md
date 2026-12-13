# Dependency specifications

- `../requirements.txt` pins the scientific core.
- `dev.txt` pins Ruff. Tests use unittest from Python.
- `notebook.txt` pins the validated Jupyter kernel, widgets, and notebook execution entry points.
- `lab.txt` adds the optional browser frontend and is separate from headless execution.
- `validated-constraints.txt` records the shared resolved versions for online installation. It does not force Windows-only packages into a Linux dependency graph.
- The two `windows-cp312-*.lock.txt` files pin all resolved dependencies and wheel hashes for Windows AMD64 and CPython 3.12. They contain metadata only.

Example using an existing offline wheel directory:

```powershell
uv pip install --offline --no-index --find-links $wheelDirectory --require-hashes --python .\.venv\Scripts\python.exe -r requirements/windows-cp312-notebook.lock.txt
uv pip check --python .\.venv\Scripts\python.exe
```

For Linux use the top-level requirements and add the notebook and development profiles as needed. The Windows wheel hashes are platform-specific. Linux transitive resolution is performed by uv and should be captured separately for a bit-for-bit repeatable Linux install.
