"""Reference crease patterns and CSV output for the experiments."""

import csv

from .kinematics import balanced_fourth_angle


PATTERNS = {
    "symmetric": (60, 60, 60, 60),
    "paired_change": (60, 60, 65, 65),
    "one_corner_change": (60, 60, 60, 65),
    "inverse_design": (50, 60, 55, balanced_fourth_angle(50, 60, 55)),
}


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
