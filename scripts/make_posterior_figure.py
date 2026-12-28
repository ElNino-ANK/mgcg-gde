#!/usr/bin/env python3
"""Draw the two chain-based posterior triangles as a single vector figure."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from pypdf import PdfReader, PdfWriter

from make_corner import make_plot as plot_transition
from make_shared_corner import make_plot as plot_shared


def make_plot(chain_dir, output):
    """Retain the published axis ranges, weighting, smoothing and contour levels."""
    with TemporaryDirectory() as work:
        left_file = Path(work) / "transition.pdf"
        right_file = Path(work) / "shared.pdf"
        plot_transition(chain_dir, left_file)
        plot_shared(chain_dir, right_file)
        left = PdfReader(left_file).pages[0]
        right = PdfReader(right_file).pages[0]

        # Native PDF points. Each panel was drawn at its final printed height.
        gutter = 4.0
        left_width = float(left.mediabox.width)
        width = left_width + gutter + float(right.mediabox.width)
        height = max(float(left.mediabox.height), float(right.mediabox.height))
        writer = PdfWriter()
        sheet = writer.add_blank_page(width=width, height=height)
        sheet.merge_page(left)
        sheet.merge_translated_page(right, tx=left_width + gutter, ty=0)
        output.parent.mkdir(parents=True, exist_ok=True)
        writer.write(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chain_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    make_plot(args.chain_dir, args.output)
