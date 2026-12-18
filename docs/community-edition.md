# Submitting mogeometry to modular-community

It can be submitted once **molina is on modular-community**, built with
Mojo 1.3.0: mogeometry's package depends on it (see molina's
`docs/community-edition.md`). The modular-community CI builds only
against the stable channel (`https://conda.modular.com/max`), never
`max-nightly`, and a recipe that fails CI is deleted automatically after
four weeks.

To check whether molina is published:

```sh
pixi search -c https://prefix.dev/modular-community -c https://conda.modular.com/max molina
```

Status as of 2026-12-17: Mojo 1.3.0 is on the stable channel (released
that day), and `pixi.toml` and the recipe pin it. The tests pass on it,
and the recipe builds and passes its test with the CI's channels and a
molina package built locally from molina's own recipe at the commit
`pixi.toml` pins. molina isn't published yet.

## Checklist

### 1. Update mogeometry

- [x] In `pixi.toml`, move the pins from the release candidate to the
      releases, as MojoDEC does: `mojo = "==1.3.0"`, `max-core` to the
      MAX release that pairs with it, and the `mojo-compiler` build
      variant `["1.3.0"]`; and move `channels` to
      `https://conda.modular.com/max`. Bump molina's `rev` to the commit
      released for 1.3.0.
- [x] Run `pixi install`, `pixi run test` and `pixi run doc-check`, and fix
      anything 1.3.0 broke (nothing did).
- [x] In `conda.recipe/recipe.yaml`, set `mojo_version: "1.3.0"`.
- [ ] Set `molina_version` to the molina release, if it isn't 0.1.0.
      Bump `version` too if you're releasing more than 0.1.0, and keep it
      in step with `version` in `pixi.toml`.
- [ ] Once molina is published, build and test the package locally
      against the stable channel and modular-community (done already with
      `-c ../molina/output` in place of the published molina):
      ```sh
      rattler-build build --recipe conda.recipe/recipe.yaml \
        -c conda-forge -c https://conda.modular.com/max \
        -c https://prefix.dev/modular-community
      ```
      The test should print `mogeometry package OK` and `all tests passed!`.
- [ ] Commit and push. Note the full 40-character hash: `git rev-parse HEAD`.
- [ ] Optional: tag it, `git tag v0.1.0 && git push --tags`.

### 2. Add the recipe to your modular-community fork

- [ ] Sync the fork with upstream and create a branch, e.g.
      `add-mogeometry`.
- [ ] Create `recipes/mogeometry/` with copies of
      `conda.recipe/recipe.yaml` and `conda.recipe/test_package.mojo`.
- [ ] In `recipes/mogeometry/recipe.yaml`:
  - [ ] Replace the `source` entry (`path: ..`) with the pushed commit:
        ```yaml
        source:
          - git: https://github.com/bpr/mogeometry.git
            rev: <full 40-character commit hash>
        ```
  - [ ] Delete the header comment, which refers to files in the
        mogeometry repo.
- [ ] Build it with the channels the CI uses:
      ```sh
      rattler-build build --recipe recipes/mogeometry/recipe.yaml \
        -c conda-forge -c https://conda.modular.com/max \
        -c https://prefix.dev/modular-community
      ```

### 3. Open the pull request

- [ ] Commit `recipes/mogeometry/` and open a PR against
      `modular/modular-community`.
- [ ] Watch the CI. The recipe skips linux-aarch64 and osx-arm64 (molina
      is x86-64 Linux only), so only linux-64 should build.
- [ ] No CodeQL setup is needed. That is required only for packages
      containing Python or other non-Mojo code, and the package is all
      Mojo.

### 4. After it's merged

- [ ] In `README.md`, add install instructions: add
      `https://repo.prefix.dev/modular-community` to `channels` in
      `pixi.toml`, then `pixi add mogeometry`.

## Later releases

- New mogeometry version: bump `version` (recipe and `pixi.toml`), set
  `build.number: 0`, push, then update `rev` (and `version`) in
  `recipes/mogeometry/recipe.yaml` and open a new PR.
- New Mojo release, same mogeometry: once molina is rebuilt for it, change
  `mojo_version` (and `molina_version` if molina needed a new version),
  increment `build.number`, and open a PR. The compiler and molina are
  pinned exactly because a `.mojoc` only loads in the compiler that built
  it.

See `docs/publishing.md` for how the recipe works.
