# Writing code and doc strings

mogeometry follows the Mojo standard library's
[style guide](https://github.com/modular/modular/blob/main/Mojo/docs/contributing/stdlib/code-style.md)
and its
[doc string style guide](https://github.com/modular/modular/blob/main/Mojo/docs/contributing/stdlib/docstring-style-guide.md).
This file restates the rules that matter here, with this project's
examples, and adds what is specific to a port of geometry-central. Where
it is silent, the guides decide. Their stdlib-only rules (the Modular
license header, the leaf-dependency rule, the `src/` and `test/` layout,
mirroring the source tree in tests) do not apply: each file keeps the
header in AGENTS.md, Porting, and tests stay flat in `tests/`, one file
per area.

The API reference is generated from the doc strings, so they are the
documentation. Every public module, struct, trait, field, `comptime`
alias, function, and method (dunders included) needs one.

## Names

- `snake_case` for functions, methods, variables, fields, value
  parameters, and modules; `PascalCase` for structs, traits, and type
  parameters; `SCREAMING_SNAKE_CASE` for module-level `comptime` values
  (`GEODESIC_INF`), `snake_case` for local ones. Private names start
  with `_`.
- No camelCase anywhere in the library, its tests, its drivers written
  in Mojo, or the docs: code, doc strings, comments, and messages.
  geometry-central's camel-case names are written in their `snake_case`
  form (`vertex_geodesic_distance_within_radius`), which for most
  functions is the port's own name; its file names stay as they are
  (`exact_geodesics.h`). Only the C++ reference drivers in `tests/data/`
  use geometry-central's names as they are, since they call its API.
- Descriptive parameter names, not single letters: `[origin: ImmOrigin]`,
  `[quantity: Int]`, `[ElementType: Copyable]`. Type parameters come
  before value parameters.
- A type parameter that is inferred from one argument and not used
  again is written `Some[Trait]`:

  ```mojo
  def heat_method_distance(mut geom: Some[IntrinsicGeometry], v: Vertex) raises GeometryError -> ...
  ```

  A type parameter used twice (two arguments of the same type, or an
  argument and the result) stays named: `[GeometryType: IntrinsicGeometry]`.

## Code

- `mojo format` (`pixi run format`) is the formatting.
- Explicit copies are `values.copy()`, not the copy initializer,
  `List[Int](copy=values)`. A new struct is
  `Copyable` but not `ImplicitlyCopyable` unless copying it is O(1).
- Import each name you use, from the module that defines it, sorted;
  no `import *`.
- A struct with more than a few members is divided by banner comments,
  in this order (leave out empty sections):

  ```mojo
  # ===------------------------------------------------------------------=== #
  # Comptime members
  # ===------------------------------------------------------------------=== #
  ```

  Comptime members; Fields; Life cycle methods (`__init__`, the copy and move
  initializers, `__del__`); Factory methods (`@staticmethod`); Operator
  dunders (indexing, iteration, containment, arithmetic); Trait
  implementations (`__len__`, `__bool__`, `write_to`, ...); Methods.
  Private methods go last, under "Private methods".
- `debug_assert` messages say what was expected and what was found, and
  allocate nothing.
- Benchmarks are `benchmarks/bench_*.mojo`; tests are `tests/test_*.mojo`
  and use the `std.testing` assertions.

## Doc strings

Markdown, in the Google style with Mojo's `Parameters:` and
`Constraints:` sections. Wrap at 80 columns (`mojo format` does not
reflow prose). Write flat, precise, American English, one idea per
sentence; write out "for example" and "that is"; no "note that",
"simply", "just", "obviously"; state only what is true now.

### Summary

The first line (or sentence) stands alone, since editors show it on
hover:

- a present-tense verb phrase with no subject, ending with a period:
  `Returns the geodesic distance from a vertex to every vertex.`,
  `Computes ...`, `Builds ...`, `Represents ...`, `Holds ...`;
- never "This function", "This struct", "This module";
- it does not repeat the symbol's name.

A field's or alias's doc string may be a noun phrase
(`"""The edge lengths of the mesh."""`), placed after the declaration.

### Body

After a blank line: what a caller needs that the summary and sections
do not give: behavior at edge cases, how it relates to other APIs, the
method it implements, its cost when that is not obvious. Prose, not new
headings; italicize a new concept at first use; Markdown links for
papers and outside references. Code (keywords, names, arguments,
expressions) goes in backticks; functions in prose are written `name()`.
Formulas are written in backticks as code (`sqrt(l^2 - h^2)`), not
inline `$...$`.

### Sections

In this order, each only where it applies, each at most once:
`Parameters:`, `Args:`, `Returns:`, `Raises:`, `Preconditions:`,
`Constraints:`, `Safety:`, then `Performance:`, `See:`, `Examples:`
(always last).

- `Parameters:` and `Args:`: one entry per parameter or argument (not
  `self`, not an `out` argument), in declaration order, each
  `name: Description.` starting with a capital and ending with a
  period; a default is stated inline (`max_iterations: The most
  iterations (defaults to 50).`). Continuation lines indent 4 more.
- `Returns:` is a sentence: `The distance at each vertex.` Never
  "None".
- `Raises:` names the error type, then the condition:
  `GeometryError: If a face is not a triangle.` mogeometry raises only
  `GeometryError` (`mogeometry/errors.mojo`).
- `Preconditions:` is for a `debug_assert` the caller must satisfy (the
  program stops; it cannot be caught), always plural:
  `The handle must belong to this mesh.`
- `Constraints:` is for compile-time requirements (`comptime assert`,
  `where`).
- `Examples:` holds a fenced `mojo` block, the fence at the section's
  indent; concrete names (`distances`, `source`), expected values as
  `# value` comments.

```mojo
def heat_method_distance(
    mut geom: Some[IntrinsicGeometry], source: Vertex
) raises GeometryError -> VertexData[Float64]:
    """Returns the geodesic distance from a vertex to every vertex, by the
    heat method.

    Distances are shifted so that the source's is 0. Building a
    `HeatMethodDistanceSolver` once is cheaper for several sources.

    Args:
        geom: The geometry (a triangle mesh).
        source: The vertex the distance is measured from.

    Returns:
        The distance at each vertex of the mesh.

    Raises:
        GeometryError: If the mesh is not triangular.
    """
```

### Levels

- **Package** (`__init__.mojo`): what the package is for and when to use
  it, in a verb-phrase summary and a paragraph or two; no list of every
  symbol (the reference has that).
- **Module**: a verb-phrase summary (`Computes the exact geodesic
  distance ...`), then a paragraph on what the module offers and how its
  pieces relate, then the module's port notes (below), then `Examples:`.
  No title line.
- **Struct or trait**: a verb-phrase summary (`Represents ...`,
  `Holds ...`, `Solves ...`), `Parameters:`, a paragraph on its design or
  how it differs from related types, `Examples:`.
- **Method or function**: as above. Use the terminology "argument"
  (run time) and "parameter" (compile time), "struct", "trait",
  "conforms to" (a struct to a trait), "refines" (a trait to a trait).

Code in doc strings is not compiled or run (Mojo has no doctest
runner), so keep examples short and check them by hand; the tests are
the checked usage.

## Ported code

Each file's header names the geometry-central file it follows (AGENTS.md,
Porting). A module's doc string ends its body with the port notes, as
paragraphs after the description and before `Examples:`:

- *Differences from geometry-central:* renamings that are not
  mechanical (geometry-central's `get_distance` is `distance()`), and
  changes of interface (a raised error where it returns garbage, a
  struct where it returns a tuple).
- *Where geometry-central is wrong:* each bug the port fixes, with the
  evidence (what was measured, on which input).

A function says it is ported only when its behavior differs.

## Checking

```sh
pixi run doc-check                       # fail if any file got worse
pixi run doc-check --list surface/heat   # the warnings in matching files
pixi run doc-check --update              # record the counts after fixing some
```

`mojo doc --diagnose-missing-doc-strings` warns about missing doc strings
and missing sections. `doc-check` counts its warnings per file and fails
when a file has more than `docs/docstring-baseline.txt` records. Every
file is at zero, so the baseline is empty and any warning fails the
check: document new code as you write it. (`--update` exists for a
future tool version that adds new kinds of warning; it should not be
used to excuse undocumented code.) The tool does not check the summary
form, the section order, or the wording; review does.
