"""Command line: python -m vnv matrix | list.

matrix: build the traceability matrix (see vnv/matrix.py --help).
list: print the requirements with their levels and limits.
"""

import sys

from vnv import matrix
from vnv import requirements as vreq


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ('-h', '--help'):
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == 'matrix':
        return matrix.main(rest)
    if cmd == 'list':
        for r in vreq.load()['requirements']:
            print(f'{r["id"]:<9} {"/".join(r["level"]):<12} {vreq.describe(r["limit"]):<14} '
                  f'{" ".join(r["text"].split())}')
        return 0
    print(f'unknown command {cmd!r}\n{__doc__}')
    return 2


if __name__ == '__main__':
    sys.exit(main())
