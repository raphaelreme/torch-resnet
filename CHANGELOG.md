# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-29

### Added

- `protocols.py` exposing runtime-checkable `Shortcut` and `Block` protocols that
  describe the interfaces the resnet builders expect.

### Changed

- **BREAKING:** Keyword-only arguments. Optional (mostly boolean) arguments across the
  public API must now be passed by name:
  - `resnet_init`: `zero_init_residual`.
  - CIFAR ResNet / PreActResNet variants (`ResNet20`, `ResNet32`, `ResNet44`,
    `ResNet56`, `ResNet110`, `ResNet164`, `ResNet1001`, `ResNet1202` and their
    `PreActResNet*` counterparts): `small_images`.
  - Wide variants (`WideResNet16`, `WideResNet28`, `WideResNet40` and their
    `PreActWideResNet*` counterparts): `drop_rate` and `small_images`.

  For example, `ResNet20(False)` becomes `ResNet20(small_images=False)` and
  `WideResNet28(0.3, True)` becomes `WideResNet28(drop_rate=0.3, small_images=True)`.
- `IdentityShortcut` now raises a `ValueError` (instead of using `assert`) when it
  cannot handle the requested feature reduction, so the check still fires when Python
  runs with assertions disabled (`-O`).
- Dropped support for Python 3.7, 3.8, 3.9 and 3.10. The minimum supported version is
  now Python 3.11 (`requires-python >= 3.11`).
- Officially added support for Python 3.13, 3.14 and 3.15.
- Moved to a `src/` layout and switched to modern tooling: `uv` / `uv_build` for
  packaging, `ruff` for linting (replacing `pylint`) and `pre-commit`.

### Removed

- Dropped `setup.py`, `setup.cfg` and the `requirements-dev.txt` / `.pylintrc` files in
  favor of a single `pyproject.toml`.

[0.1.0]: https://github.com/raphaelreme/torch-resnet/compare/v0.0.4...v0.1.0
