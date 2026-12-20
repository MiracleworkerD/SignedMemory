# Checking the Lean certificates

[← Overview](../README.md)

Lean is a proof assistant; Lake manages a Lean project's dependencies and builds. Python and uv do not install either tool. The repository pins **Lean 4.34.0-rc2** in `formal/lean-toolchain` and Mathlib commit `85e3a25e006c35636f0e53b0e9296caca2685bc0` in the Lake configuration and manifest.

## 1. Install elan and Git

[elan](https://github.com/leanprover/elan) installs the Lean version requested by each project. Git is needed to fetch Mathlib. On Ubuntu/WSL, if these utilities are missing:

```bash
sudo apt-get update
sudo apt-get install -y curl git build-essential
```

Install elan on Linux/macOS:

```bash
curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y --default-toolchain none
```

Close and reopen the terminal. Check `elan --version` and `git --version`. Windows users can use WSL2 for these commands, or follow the [official Lean installation guide](https://leanprover-community.github.io/get_started.html).

## 2. Fetch the pinned project dependencies

From the repository root:

```bash
cd formal
lake --version
lake exe cache get
```

The first Lake command may download the pinned Lean toolchain. `lake exe cache get` obtains Mathlib's compiled dependency cache, avoiding a full Mathlib source build. The first run requires network access and several GB of free disk space. Leave `lean-toolchain`, `lakefile.toml`, and `lake-manifest.json` together; they specify the complete project configuration. [Mathlib project instructions](https://leanprover-community.github.io/install/project.html) explain the dependency cache.

## 3. Check the proof file

Still inside `formal/`:

```bash
lake env lean MemoryMatching.lean
```

Success means the process exits with code zero and prints the dependencies of seven declarations. Lines mentioning `propext`, `Classical.choice`, and `Quot.sound` describe Lean/Mathlib's standard foundations; they are not unresolved proofs. The source contains no `sorry` and declares no new axioms.

To build the Lean library as well:

```bash
lake build
cd ..
```

## Scope of the certificates

| Declaration | Mathematical content |
|:--|:--|
| `a_sub_b` | Coefficient difference identity |
| `stationary_b_eq_nu_a` | Stationary-weight identity |
| `stableRoot_quadratic` | Closed-form root satisfies its quadratic |
| `stableRoot_mem_Ioo` | Strict bounds on the root |
| `hasDerivAt_A` | First derivative formula |
| `hasDerivAt_A_first` | Second derivative formula |
| `A_second_expression_pos` | Positivity of the second-derivative expression |

These certify algebra and calculus used in the scalar memory analysis. The stochastic model, infinite-dimensional optimality, innovation criterion, and finite-start colored-kernel theorem are established analytically in the paper, not formalized by these seven declarations.

## Using an existing Mathlib installation

If you already have a built Mathlib project at the pinned commit/toolchain, you can reuse it:

```bash
uv run --locked python formal/check.py --mathlib-project /path/to/your/mathlib-project
```

Replace the example path with the directory containing that project's Lake configuration. The runner invokes Lean in that project and writes `formal/check.log` here. This route is optional; the standalone `formal/` project above is sufficient for a new installation.

## Troubleshooting

- **`lake` is not found:** reopen the terminal; check that elan's `bin` directory was added to PATH.
- **`Mathlib` is missing:** run `lake exe cache get` from `formal/`, with network access.
- **Toolchain mismatch:** run commands from `formal/`; elan selects its `lean-toolchain` automatically.
- **Cache download failure:** restore network access and rerun the cache command. Building all of Mathlib locally is possible but substantially more expensive.
