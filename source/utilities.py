"""
NOTE: Functions here are from Kofoed (2026) [2]
"""


import matplotlib as mpl
from pathlib import Path

def use_latex_fonts(font_size=14):
    """
    Configure Matplotlib to use LaTeX fonts.

    Requires a working LaTeX installation, such as M
    Parameters
    ----------
    font_size: int
        Base font size for the plot. Default is 14.
    """


    mpl.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],

        "font.size": font_size,
        "figure.titlesize": font_size + 2,
        "axes.labelsize": font_size - 2,
        "axes.titlesize": font_size,
        "xtick.labelsize": font_size - 2,
        "ytick.labelsize": font_size - 2,
        "legend.fontsize": font_size - 3 ,

        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,

        "text.latex.preamble": r"""
            \usepackage{amsmath}
            \usepackage{amssymb}
        """,
    })

def save_plot(
    fig,
    filename,
    folder="figures",
    formats=("pdf",),
    dpi=300,
    bbox_inches="tight",
    pad_inches=0.02,
):
    """
    Save a matplotlib figure to one or more formats.

    Parameters
    ----------
    fig: matplotlib.figure.Figure
        The figure object to save.
    filename: str
        File name without extension
    folder: str | Path
        Output folder.
    formats: tuple[str, ...]
        Output formats, e.g. ("pdf",) or ("pdf", "png").
    dpi: int
        Resolution for raster formats such as PNG.
    bbox_inches: str
        Use "tight" to remove excess whitespace.
    pad_inches: float
        Padding around the saved figure.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    filename = Path(filename).stem

    for fmt in formats:
        path = folder / f"{filename}.{fmt}"
        fig.savefig(
            path,
            format=fmt,
            dpi=dpi,
            bbox_inches=bbox_inches,
            pad_inches=pad_inches,
        )
        print(f"Saved: {path}")
