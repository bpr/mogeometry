# ===----------------------------------------------------------------------=== #
# mogeometry: tests of `GeometryError`: its text, and the errors that convert
# to it.
# ===----------------------------------------------------------------------=== #

from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from molina.errors import LinalgError

from mogeometry import GeometryError


def _from_molina() raises GeometryError:
    raise LinalgError(.singular, "molina's words")


def _from_file() raises GeometryError:
    with open("no/such/file", "r") as f:
        _ = f.read()


def test_text() raises:
    """An error prints its message, without the kind."""
    assert_equal(String(GeometryError(.shape, t"{2} by {3}")), "2 by 3")


def test_from_molina() raises:
    """An error of molina's keeps its kind and message."""
    assert_true(GeometryError(LinalgError(.shape, "m")).kind == .shape)
    assert_true(GeometryError(LinalgError(.index, "m")).kind == .index)
    assert_true(GeometryError(LinalgError(.value, "m")).kind == .value)
    assert_true(GeometryError(LinalgError(.structure, "m")).kind == .value)
    assert_true(GeometryError(LinalgError(.singular, "m")).kind == .singular)
    assert_true(
        GeometryError(LinalgError(.not_definite, "m")).kind == .not_definite
    )
    assert_true(
        GeometryError(LinalgError(.not_symmetric, "m")).kind == .not_symmetric
    )
    assert_true(
        GeometryError(LinalgError(.not_converged, "m")).kind == .not_converged
    )
    assert_true(GeometryError(LinalgError(.external, "m")).kind == .external)
    assert_true(GeometryError(LinalgError(.internal, "m")).kind == .internal)
    with assert_raises(
        check=lambda (e: GeometryError): e.kind == .singular
        and e.message == "molina's words"
    ):
        _from_molina()


def test_from_file() raises:
    """A file that cannot be opened is of kind `file`."""
    with assert_raises(check=lambda (e: GeometryError): e.kind == .file):
        _from_file()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
