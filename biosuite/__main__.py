"""``python -m biosuite`` — the same entry point as the ``biosuite`` script.

``python -m biosuite`` used to fail with ``No module named biosuite.__main__``;
the console script and the module now run the identical ``main_cli``.
"""
import sys

from .cli.menu import main_cli


def main(argv=None):
    """Run the CLI and hand its exit code back to ``sys.exit``."""
    return main_cli(sys.argv[1:] if argv is None else argv)


if __name__ == '__main__':
    sys.exit(main())
