"""What mogeometry raises (`mogeometry.errors`): `GeometryError`, with its kind.

```mojo
from mogeometry import GeometryError, ManifoldSurfaceMesh

def is_manifold(faces: List[List[Int]]) raises GeometryError -> Bool:
    try:
        _ = ManifoldSurfaceMesh(faces)
        return True
    except e:
        if e.kind == .connectivity:
            return False
        raise e^
```
"""

from std.io import IOError

from molina.errors import LinalgError


enum GeometryErrorKind(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Tells what went wrong, for a caller that handles some failures.

    The enum is open: later releases can add kinds, so a `match` over it needs a
    `case _` arm.
    """

    case shape
    """Sizes do not fit: of a list and the elements it is for, or of a matrix."""
    case index
    """An index is out of range, an element is not in the mesh, or a file has no
    element or property of a name."""
    case value
    """An argument is outside the values it can have."""
    case mismatch
    """An argument belongs to another mesh or geometry, or to an earlier
    generation of this one."""
    case unsupported
    """The mesh is not of the kind the operation needs, such as all triangles or
    a disk, or an element is not one it can change."""
    case connectivity
    """Faces do not make a mesh, or the parts of a mesh are inconsistent."""
    case geometry
    """Lengths or positions are degenerate or not finite."""
    case state
    """The object is not in the state the call needs, such as an empty path."""
    case singular
    """A matrix is singular, or too close to it to be factored."""
    case not_definite
    """A matrix that must be positive definite is not."""
    case not_symmetric
    """A matrix that must be symmetric is not."""
    case not_converged
    """An iteration did not converge in the steps it may take."""
    case file
    """A file cannot be read or written."""
    case format
    """A file does not hold what it should, or cannot hold what was given."""
    case external
    """Code of the caller's failed."""
    case internal
    """A bug in mogeometry or molina."""

    comptime _enum_is_exhaustive = False


struct GeometryError(Copyable, Writable):
    """The failure of an operation of mogeometry."""

    var kind: GeometryErrorKind
    """What went wrong."""
    var message: String
    """The description, with the operation and the sizes or values."""

    def __init__(out self, kind: GeometryErrorKind, message: Some[Writable]):
        """Describes a failure.

        Args:
            kind: What went wrong.
            message: The description.
        """
        self.kind = kind
        self.message = String(message)

    @implicit
    def __init__(out self, error: LinalgError):
        """Converts a failure of molina's: of the same kind, or `value` for
        arrays that are inconsistent.

        Args:
            error: The failure.
        """
        match error.kind:
            case .shape:
                self.kind = .shape
            case .index:
                self.kind = .index
            case .value:
                self.kind = .value
            case .structure:
                self.kind = .value
            case .singular:
                self.kind = .singular
            case .not_definite:
                self.kind = .not_definite
            case .not_symmetric:
                self.kind = .not_symmetric
            case .not_converged:
                self.kind = .not_converged
            case .external:
                self.kind = .external
            case _:
                self.kind = .internal
        self.message = error.message.copy()

    @implicit
    def __init__(out self, error: IOError):
        """Converts the failure of a file operation: of kind `file`.

        Args:
            error: The failure.
        """
        self.kind = .file
        self.message = String(error)

    def write_to(self, mut writer: Some[Writer]):
        """Writes the description, without the kind.

        Args:
            writer: Where to write.
        """
        writer.write(self.message)
