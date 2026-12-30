# Publishing mogeometry

mogeometry is published to [Mojo Forge](https://prefix.dev/channels/mojo-forge)
(`https://forge.mojolang.org`) as `mogeometry`, a `noarch` conda package of its
`.mojo` sources, built by `pixi-build-mojo` from the `[package]` tables of
`pixi.toml`. The user's Mojo compiles them, so one package serves Mojo 1.3 and
1.4. It runs on Linux (x86-64 and ARM) and macOS (Apple silicon), with molina
0.2.2 or newer.

`LICENSES` is `LICENSE` followed by `NOTICE`, as a package can name only one
license file. Write it again if either changes.

## Upper bounds

`[package.run-dependencies]` has an upper bound on `mojo` and on `molina`,
because a new minor version of either may break this one, and a published
package can't be changed. To raise a bound, run the tests with the new version
first, then release. The job `nightly` of `.github/workflows/test.yml` runs them
every week with the newest Mojo nightly.

## Trying a package

```sh
pixi publish --path . --target-dir /tmp/mogeometry-build
```

## Releasing a version

The first time, claim the name `mogeometry` at
<https://prefix.dev/channels/mojo-forge/claim> and link it to `bpr/mogeometry` and
`publish.yml`.

1. If mogeometry needs a change to molina, release molina first, and raise the
   lower bound on it in both `[dependencies]` and `[package.run-dependencies]`.
2. Run `pixi run test` and `pixi run doc-check`.
3. Set `version` in `pixi.toml`, commit, and push.
4. `git tag v0.1.0 && git push origin v0.1.0`, with that version. The tag
   starts `.github/workflows/publish.yml`, which signs in to prefix.dev as
   that workflow, without a stored key.
5. In an empty directory, add `mogeometry` to a new project (README.md) and run
   `tests/package/test_package.mojo` there, without `-I`.
