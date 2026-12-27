# Publishing mogeometry

mogeometry is packaged as a conda package with
[rattler-build](https://rattler-build.prefix.dev/). The recipe is
`conda.recipe/recipe.yaml`. The package installs one file,
`lib/mojo/mogeometry.mojoc`, which Mojo finds without any `-I` flag.

## Dependencies

- `mojo-compiler`, pinned exactly: a `.mojoc` only loads in the compiler
  that built it. mogeometry imports nothing from MAX, so the package
  doesn't need `max-core` (only `pixi.toml` pins it, to match MojoDEC).
- `molina`, the linear algebra, pinned exactly (`molina_version`):
  `mogeometry.mojoc` is compiled against `molina.mojoc`, so it needs the
  molina build made with the same compiler. molina has its own recipe
  (`conda.recipe/` in the molina repository).

`molina` is listed under `build` as well as `host` because the compiler
only searches its own environment for imported `.mojoc` files. molina is
x86-64 Linux only, so the recipe skips every other platform.

## Building locally

molina is on modular-community, so its package comes from there:

```sh
rattler-build build --recipe conda.recipe/recipe.yaml \
  -c conda-forge -c https://conda.modular.com/max \
  -c https://prefix.dev/modular-community
```

`molina_version` in the recipe is the version on that channel, which can be
older than the one `pixi.toml` takes from Mojo Forge. (A molina built locally
is not found by adding its output directory as a channel: with strict channel
priority, the one on modular-community hides it.)

The command builds the working tree, runs
`conda.recipe/test_package.mojo` against the installed package (a mesh
built from a grid, and heat-method geodesic distance on it), and writes
`output/linux-64/mogeometry-<version>-*.conda`.

## The modular-community channel

Community packages live in
[modular/modular-community](https://github.com/modular/modular-community).
Its CI builds every recipe with the channels `conda-forge`,
`https://conda.modular.com/max` and `https://prefix.dev/modular-community`.
It does **not** use `max-nightly`. A recipe that needs a nightly compiler
can't resolve its dependencies there. The CI records the failure, and a
recipe still failing after four weeks is deleted automatically.

mogeometry needs Mojo 1.3. Mojo 1.3.0 has been on the stable `max`
channel since 2026-12-17, and the recipe pins it. molina 0.1.0, built with
that compiler, has been on modular-community since 2026-12-22, so
mogeometry can be submitted.

### Submitting

1. Push the release commit to https://github.com/bpr/mogeometry.
2. In a fork of modular-community, copy `conda.recipe/recipe.yaml` and
   `conda.recipe/test_package.mojo` to `recipes/mogeometry/`.
3. In `recipes/mogeometry/recipe.yaml`:
   - replace the `source` entry with
     ```yaml
     source:
       - git: https://github.com/bpr/mogeometry.git
         rev: <full 40-character commit SHA>
     ```
   - set `mojo_version` to the stable release, e.g. `"1.3.0"`, and
     `molina_version` to the molina release on modular-community.
4. Build it there with the same channels the CI uses:
   ```sh
   rattler-build build --recipe recipes/mogeometry/recipe.yaml \
     -c conda-forge -c https://conda.modular.com/max \
     -c https://prefix.dev/modular-community
   ```
5. Open a pull request.

mogeometry is pure Mojo, so the CodeQL requirement for packages that
contain Python or other languages doesn't apply. (The Python scripts under
`docs/` are build tools that aren't packaged.)

### Releasing a new version

Bump `version` in `conda.recipe/recipe.yaml` and `pixi.toml`, set
`build.number` back to 0, and update `rev` in the modular-community recipe.
To rebuild the same version for a new Mojo release, change `mojo_version`
and increment `build.number`, after molina has been rebuilt for that
release.
