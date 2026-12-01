# Contributing

## Branching (Git Flow)

- `main`: released, citable states only (tagged `vX.Y.Z`).
- `develop`: integration branch; every feature is merged here with `--no-ff`.
- `feat/<topic>`, `fix/<topic>`, `docs/<topic>`, `exp/<topic>`, `ci/<topic>`: short-lived branches from `develop`.
- Releases: `develop` → `main` through a release merge and a tag.

## Commit messages (gitmoji + Conventional Commits)

```
<gitmoji> <type>(<scope>): <summary>
```

| gitmoji | type | use |
|---|---|---|
| 🎉 | chore | initial commit |
| ✨ | feat | new feature |
| 🐛 | fix | bug fix |
| ⚗️ | exp | experiments and analysis scripts |
| 📊 / 📈 | data | results, figures |
| ✅ | test | tests |
| 📝 | docs | documentation and paper |
| 👷 | ci | CI pipeline |
| 🔧 | chore | configuration |
| ♻️ | refactor | refactoring |

Example: `✨ feat(twin): add per-cell belief with temporal decay`.

## Checks

```bash
pip install -r requirements-dev.txt
ruff check urban_twin tests
pytest -q
```
