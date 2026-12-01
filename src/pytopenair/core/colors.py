"""1:1 Python port of R ``openair`` colour palettes (``openColours.R``)."""

from __future__ import annotations

import ctypes
import ctypes.util
import math
import re
from typing import Any, Sequence

import numpy as np
import pandas as pd


def _load_fma():
    if hasattr(math, "fma"):
        return math.fma
    for lib_name in ("libSystem.B.dylib", ctypes.util.find_library("m")):
        if not lib_name:
            continue
        try:
            lib = ctypes.CDLL(lib_name)
            fn = lib.fma
            fn.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double]
            fn.restype = ctypes.c_double
            return fn
        except OSError:
            continue
    return lambda a, b, c: a * b + c


_fma = _load_fma()

# ColorBrewer palette names
_BREWER_DIV_SCHEMES: tuple[str, ...] = (
    "BrBG",
    "PiYG",
    "PRGn",
    "PuOr",
    "RdBu",
    "RdGy",
    "RdYlBu",
    "RdYlGn",
    "Spectral",
)

_BREWER_QUAL_SCHEMES: tuple[str, ...] = (
    "Accent",
    "Dark2",
    "Paired",
    "Pastel1",
    "Pastel2",
    "Set1",
    "Set2",
    "Set3",
)

_BREWER_SEQ_SCHEMES: tuple[str, ...] = (
    "Blues",
    "BuGn",
    "BuPu",
    "GnBu",
    "Greens",
    "Greys",
    "Oranges",
    "OrRd",
    "PuBu",
    "PuBuGn",
    "PuRd",
    "Purples",
    "RdPu",
    "Reds",
    "YlGn",
    "YlGnBu",
    "YlOrBr",
    "YlOrRd",
)

_BREWER_SCHEMES: tuple[str, ...] = (
    *_BREWER_DIV_SCHEMES,
    *_BREWER_QUAL_SCHEMES,
    *_BREWER_SEQ_SCHEMES,
)

_QUALNUM: dict[str, int] = dict(zip(_BREWER_QUAL_SCHEMES, (8, 8, 12, 9, 8, 9, 8, 12)))

_MAXCOLORS: dict[str, int] = {
    **{k: 11 for k in _BREWER_DIV_SCHEMES},
    **_QUALNUM,
    **{k: 9 for k in _BREWER_SEQ_SCHEMES},
}

_QUAL_SCHEMES: dict[str, int] = {
    "okabeito": 9,
    "cbPalette": 9,
    "daqi": 10,
    "daqi.bands": 4,
    "gaf.cat": 6,
    "gaf.focus": 2,
    "tableau": 10,
    "observable": 10,
    "tol": 7,
    "tol.bright": 7,
    "tol.highcontrast": 3,
    "tol.vibrant": 7,
    "tol.muted": 10,
    "tol.mediumcontrast": 6,
    "tol.pale": 6,
    "tol.dark": 6,
    "tol.light": 9,
}

_DIV_SCHEMES: tuple[str, ...] = (
    "broc",
    "cork",
    "vik",
    "lisbon",
    "tofino",
    "berlin",
    "roma",
    "bam",
    "vanimo",
    "managua",
)

_SEQ_SCHEMES: tuple[str, ...] = (
    "default",
    "hue",
    "greyscale",
    "increment",
    "heat",
    "jet",
    "turbo",
    "viridis",
    "magma",
    "inferno",
    "plasma",
    "cividis",
    "rocket",
    "mako",
    "gaf.seq",
    "acton",
    "bamO",
    "bamako",
    "batlow",
    "batlowK",
    "batlowW",
    "bilbao",
    "brocO",
    "buda",
    "corkO",
    "davos",
    "devon",
    "glasgow",
    "grayC",
    "hawaii",
    "imola",
    "lajolla",
    "lapaz",
    "lipari",
    "navia",
    "naviaW",
    "nuuk",
    "oslo",
    "romaO",
    "tokyo",
    "turku",
    "vikO",
)

_ALL_SCHEMES: set[str] = {
    *_SEQ_SCHEMES,
    *_BREWER_SEQ_SCHEMES,
    *_DIV_SCHEMES,
    *_BREWER_DIV_SCHEMES,
    *_QUAL_SCHEMES.keys(),
    *_BREWER_QUAL_SCHEMES,
    "brewer1",
}

# Exact RColorBrewer::brewer.pal(n, name) lookup tables
_BREWER_PALS: dict[str, dict[int, tuple[str, ...]]] = {
    "BrBG": {
        3: ("#D8B365", "#F5F5F5", "#5AB4AC"),
        4: ("#A6611A", "#DFC27D", "#80CDC1", "#018571"),
        5: ("#A6611A", "#DFC27D", "#F5F5F5", "#80CDC1", "#018571"),
        6: ("#8C510A", "#D8B365", "#F6E8C3", "#C7EAE5", "#5AB4AC", "#01665E"),
        7: ("#8C510A", "#D8B365", "#F6E8C3", "#F5F5F5", "#C7EAE5", "#5AB4AC", "#01665E"),
        8: ("#8C510A", "#BF812D", "#DFC27D", "#F6E8C3", "#C7EAE5", "#80CDC1", "#35978F", "#01665E"),
        9: ("#8C510A", "#BF812D", "#DFC27D", "#F6E8C3", "#F5F5F5", "#C7EAE5", "#80CDC1", "#35978F", "#01665E"),
        10: ("#543005", "#8C510A", "#BF812D", "#DFC27D", "#F6E8C3", "#C7EAE5", "#80CDC1", "#35978F", "#01665E", "#003C30"),
        11: ("#543005", "#8C510A", "#BF812D", "#DFC27D", "#F6E8C3", "#F5F5F5", "#C7EAE5", "#80CDC1", "#35978F", "#01665E", "#003C30"),
    },
    "PiYG": {
        3: ("#E9A3C9", "#F7F7F7", "#A1D76A"),
        4: ("#D01C8B", "#F1B6DA", "#B8E186", "#4DAC26"),
        5: ("#D01C8B", "#F1B6DA", "#F7F7F7", "#B8E186", "#4DAC26"),
        6: ("#C51B7D", "#E9A3C9", "#FDE0EF", "#E6F5D0", "#A1D76A", "#4D9221"),
        7: ("#C51B7D", "#E9A3C9", "#FDE0EF", "#F7F7F7", "#E6F5D0", "#A1D76A", "#4D9221"),
        8: ("#C51B7D", "#DE77AE", "#F1B6DA", "#FDE0EF", "#E6F5D0", "#B8E186", "#7FBC41", "#4D9221"),
        9: ("#C51B7D", "#DE77AE", "#F1B6DA", "#FDE0EF", "#F7F7F7", "#E6F5D0", "#B8E186", "#7FBC41", "#4D9221"),
        10: ("#8E0152", "#C51B7D", "#DE77AE", "#F1B6DA", "#FDE0EF", "#E6F5D0", "#B8E186", "#7FBC41", "#4D9221", "#276419"),
        11: ("#8E0152", "#C51B7D", "#DE77AE", "#F1B6DA", "#FDE0EF", "#F7F7F7", "#E6F5D0", "#B8E186", "#7FBC41", "#4D9221", "#276419"),
    },
    "PRGn": {
        3: ("#AF8DC3", "#F7F7F7", "#7FBF7B"),
        4: ("#7B3294", "#C2A5CF", "#A6DBA0", "#008837"),
        5: ("#7B3294", "#C2A5CF", "#F7F7F7", "#A6DBA0", "#008837"),
        6: ("#762A83", "#AF8DC3", "#E7D4E8", "#D9F0D3", "#7FBF7B", "#1B7837"),
        7: ("#762A83", "#AF8DC3", "#E7D4E8", "#F7F7F7", "#D9F0D3", "#7FBF7B", "#1B7837"),
        8: ("#762A83", "#9970AB", "#C2A5CF", "#E7D4E8", "#D9F0D3", "#A6DBA0", "#5AAE61", "#1B7837"),
        9: ("#762A83", "#9970AB", "#C2A5CF", "#E7D4E8", "#F7F7F7", "#D9F0D3", "#A6DBA0", "#5AAE61", "#1B7837"),
        10: ("#40004B", "#762A83", "#9970AB", "#C2A5CF", "#E7D4E8", "#D9F0D3", "#A6DBA0", "#5AAE61", "#1B7837", "#00441B"),
        11: ("#40004B", "#762A83", "#9970AB", "#C2A5CF", "#E7D4E8", "#F7F7F7", "#D9F0D3", "#A6DBA0", "#5AAE61", "#1B7837", "#00441B"),
    },
    "PuOr": {
        3: ("#F1A340", "#F7F7F7", "#998EC3"),
        4: ("#E66101", "#FDB863", "#B2ABD2", "#5E3C99"),
        5: ("#E66101", "#FDB863", "#F7F7F7", "#B2ABD2", "#5E3C99"),
        6: ("#B35806", "#F1A340", "#FEE0B6", "#D8DAEB", "#998EC3", "#542788"),
        7: ("#B35806", "#F1A340", "#FEE0B6", "#F7F7F7", "#D8DAEB", "#998EC3", "#542788"),
        8: ("#B35806", "#E08214", "#FDB863", "#FEE0B6", "#D8DAEB", "#B2ABD2", "#8073AC", "#542788"),
        9: ("#B35806", "#E08214", "#FDB863", "#FEE0B6", "#F7F7F7", "#D8DAEB", "#B2ABD2", "#8073AC", "#542788"),
        10: ("#7F3B08", "#B35806", "#E08214", "#FDB863", "#FEE0B6", "#D8DAEB", "#B2ABD2", "#8073AC", "#542788", "#2D004B"),
        11: ("#7F3B08", "#B35806", "#E08214", "#FDB863", "#FEE0B6", "#F7F7F7", "#D8DAEB", "#B2ABD2", "#8073AC", "#542788", "#2D004B"),
    },
    "RdBu": {
        3: ("#EF8A62", "#F7F7F7", "#67A9CF"),
        4: ("#CA0020", "#F4A582", "#92C5DE", "#0571B0"),
        5: ("#CA0020", "#F4A582", "#F7F7F7", "#92C5DE", "#0571B0"),
        6: ("#B2182B", "#EF8A62", "#FDDBC7", "#D1E5F0", "#67A9CF", "#2166AC"),
        7: ("#B2182B", "#EF8A62", "#FDDBC7", "#F7F7F7", "#D1E5F0", "#67A9CF", "#2166AC"),
        8: ("#B2182B", "#D6604D", "#F4A582", "#FDDBC7", "#D1E5F0", "#92C5DE", "#4393C3", "#2166AC"),
        9: ("#B2182B", "#D6604D", "#F4A582", "#FDDBC7", "#F7F7F7", "#D1E5F0", "#92C5DE", "#4393C3", "#2166AC"),
        10: ("#67001F", "#B2182B", "#D6604D", "#F4A582", "#FDDBC7", "#D1E5F0", "#92C5DE", "#4393C3", "#2166AC", "#053061"),
        11: ("#67001F", "#B2182B", "#D6604D", "#F4A582", "#FDDBC7", "#F7F7F7", "#D1E5F0", "#92C5DE", "#4393C3", "#2166AC", "#053061"),
    },
    "RdGy": {
        3: ("#EF8A62", "#FFFFFF", "#999999"),
        4: ("#CA0020", "#F4A582", "#BABABA", "#404040"),
        5: ("#CA0020", "#F4A582", "#FFFFFF", "#BABABA", "#404040"),
        6: ("#B2182B", "#EF8A62", "#FDDBC7", "#E0E0E0", "#999999", "#4D4D4D"),
        7: ("#B2182B", "#EF8A62", "#FDDBC7", "#FFFFFF", "#E0E0E0", "#999999", "#4D4D4D"),
        8: ("#B2182B", "#D6604D", "#F4A582", "#FDDBC7", "#E0E0E0", "#BABABA", "#878787", "#4D4D4D"),
        9: ("#B2182B", "#D6604D", "#F4A582", "#FDDBC7", "#FFFFFF", "#E0E0E0", "#BABABA", "#878787", "#4D4D4D"),
        10: ("#67001F", "#B2182B", "#D6604D", "#F4A582", "#FDDBC7", "#E0E0E0", "#BABABA", "#878787", "#4D4D4D", "#1A1A1A"),
        11: ("#67001F", "#B2182B", "#D6604D", "#F4A582", "#FDDBC7", "#FFFFFF", "#E0E0E0", "#BABABA", "#878787", "#4D4D4D", "#1A1A1A"),
    },
    "RdYlBu": {
        3: ("#FC8D59", "#FFFFBF", "#91BFDB"),
        4: ("#D7191C", "#FDAE61", "#ABD9E9", "#2C7BB6"),
        5: ("#D7191C", "#FDAE61", "#FFFFBF", "#ABD9E9", "#2C7BB6"),
        6: ("#D73027", "#FC8D59", "#FEE090", "#E0F3F8", "#91BFDB", "#4575B4"),
        7: ("#D73027", "#FC8D59", "#FEE090", "#FFFFBF", "#E0F3F8", "#91BFDB", "#4575B4"),
        8: ("#D73027", "#F46D43", "#FDAE61", "#FEE090", "#E0F3F8", "#ABD9E9", "#74ADD1", "#4575B4"),
        9: ("#D73027", "#F46D43", "#FDAE61", "#FEE090", "#FFFFBF", "#E0F3F8", "#ABD9E9", "#74ADD1", "#4575B4"),
        10: ("#A50026", "#D73027", "#F46D43", "#FDAE61", "#FEE090", "#E0F3F8", "#ABD9E9", "#74ADD1", "#4575B4", "#313695"),
        11: ("#A50026", "#D73027", "#F46D43", "#FDAE61", "#FEE090", "#FFFFBF", "#E0F3F8", "#ABD9E9", "#74ADD1", "#4575B4", "#313695"),
    },
    "RdYlGn": {
        3: ("#FC8D59", "#FFFFBF", "#91CF60"),
        4: ("#D7191C", "#FDAE61", "#A6D96A", "#1A9641"),
        5: ("#D7191C", "#FDAE61", "#FFFFBF", "#A6D96A", "#1A9641"),
        6: ("#D73027", "#FC8D59", "#FEE08B", "#D9EF8B", "#91CF60", "#1A9850"),
        7: ("#D73027", "#FC8D59", "#FEE08B", "#FFFFBF", "#D9EF8B", "#91CF60", "#1A9850"),
        8: ("#D73027", "#F46D43", "#FDAE61", "#FEE08B", "#D9EF8B", "#A6D96A", "#66BD63", "#1A9850"),
        9: ("#D73027", "#F46D43", "#FDAE61", "#FEE08B", "#FFFFBF", "#D9EF8B", "#A6D96A", "#66BD63", "#1A9850"),
        10: ("#A50026", "#D73027", "#F46D43", "#FDAE61", "#FEE08B", "#D9EF8B", "#A6D96A", "#66BD63", "#1A9850", "#006837"),
        11: ("#A50026", "#D73027", "#F46D43", "#FDAE61", "#FEE08B", "#FFFFBF", "#D9EF8B", "#A6D96A", "#66BD63", "#1A9850", "#006837"),
    },
    "Spectral": {
        3: ("#FC8D59", "#FFFFBF", "#99D594"),
        4: ("#D7191C", "#FDAE61", "#ABDDA4", "#2B83BA"),
        5: ("#D7191C", "#FDAE61", "#FFFFBF", "#ABDDA4", "#2B83BA"),
        6: ("#D53E4F", "#FC8D59", "#FEE08B", "#E6F598", "#99D594", "#3288BD"),
        7: ("#D53E4F", "#FC8D59", "#FEE08B", "#FFFFBF", "#E6F598", "#99D594", "#3288BD"),
        8: ("#D53E4F", "#F46D43", "#FDAE61", "#FEE08B", "#E6F598", "#ABDDA4", "#66C2A5", "#3288BD"),
        9: ("#D53E4F", "#F46D43", "#FDAE61", "#FEE08B", "#FFFFBF", "#E6F598", "#ABDDA4", "#66C2A5", "#3288BD"),
        10: ("#9E0142", "#D53E4F", "#F46D43", "#FDAE61", "#FEE08B", "#E6F598", "#ABDDA4", "#66C2A5", "#3288BD", "#5E4FA2"),
        11: ("#9E0142", "#D53E4F", "#F46D43", "#FDAE61", "#FEE08B", "#FFFFBF", "#E6F598", "#ABDDA4", "#66C2A5", "#3288BD", "#5E4FA2"),
    },
    "Accent": {
        3: ("#7FC97F", "#BEAED4", "#FDC086"),
        4: ("#7FC97F", "#BEAED4", "#FDC086", "#FFFF99"),
        5: ("#7FC97F", "#BEAED4", "#FDC086", "#FFFF99", "#386CB0"),
        6: ("#7FC97F", "#BEAED4", "#FDC086", "#FFFF99", "#386CB0", "#F0027F"),
        7: ("#7FC97F", "#BEAED4", "#FDC086", "#FFFF99", "#386CB0", "#F0027F", "#BF5B17"),
        8: ("#7FC97F", "#BEAED4", "#FDC086", "#FFFF99", "#386CB0", "#F0027F", "#BF5B17", "#666666"),
    },
    "Dark2": {
        3: ("#1B9E77", "#D95F02", "#7570B3"),
        4: ("#1B9E77", "#D95F02", "#7570B3", "#E7298A"),
        5: ("#1B9E77", "#D95F02", "#7570B3", "#E7298A", "#66A61E"),
        6: ("#1B9E77", "#D95F02", "#7570B3", "#E7298A", "#66A61E", "#E6AB02"),
        7: ("#1B9E77", "#D95F02", "#7570B3", "#E7298A", "#66A61E", "#E6AB02", "#A6761D"),
        8: ("#1B9E77", "#D95F02", "#7570B3", "#E7298A", "#66A61E", "#E6AB02", "#A6761D", "#666666"),
    },
    "Paired": {
        3: ("#A6CEE3", "#1F78B4", "#B2DF8A"),
        4: ("#A6CEE3", "#1F78B4", "#B2DF8A", "#33A02C"),
        5: ("#A6CEE3", "#1F78B4", "#B2DF8A", "#33A02C", "#FB9A99"),
        6: ("#A6CEE3", "#1F78B4", "#B2DF8A", "#33A02C", "#FB9A99", "#E31A1C"),
        7: ("#A6CEE3", "#1F78B4", "#B2DF8A", "#33A02C", "#FB9A99", "#E31A1C", "#FDBF6F"),
        8: ("#A6CEE3", "#1F78B4", "#B2DF8A", "#33A02C", "#FB9A99", "#E31A1C", "#FDBF6F", "#FF7F00"),
        9: ("#A6CEE3", "#1F78B4", "#B2DF8A", "#33A02C", "#FB9A99", "#E31A1C", "#FDBF6F", "#FF7F00", "#CAB2D6"),
        10: ("#A6CEE3", "#1F78B4", "#B2DF8A", "#33A02C", "#FB9A99", "#E31A1C", "#FDBF6F", "#FF7F00", "#CAB2D6", "#6A3D9A"),
        11: ("#A6CEE3", "#1F78B4", "#B2DF8A", "#33A02C", "#FB9A99", "#E31A1C", "#FDBF6F", "#FF7F00", "#CAB2D6", "#6A3D9A", "#FFFF99"),
        12: ("#A6CEE3", "#1F78B4", "#B2DF8A", "#33A02C", "#FB9A99", "#E31A1C", "#FDBF6F", "#FF7F00", "#CAB2D6", "#6A3D9A", "#FFFF99", "#B15928"),
    },
    "Pastel1": {
        3: ("#FBB4AE", "#B3CDE3", "#CCEBC5"),
        4: ("#FBB4AE", "#B3CDE3", "#CCEBC5", "#DECBE4"),
        5: ("#FBB4AE", "#B3CDE3", "#CCEBC5", "#DECBE4", "#FED9A6"),
        6: ("#FBB4AE", "#B3CDE3", "#CCEBC5", "#DECBE4", "#FED9A6", "#FFFFCC"),
        7: ("#FBB4AE", "#B3CDE3", "#CCEBC5", "#DECBE4", "#FED9A6", "#FFFFCC", "#E5D8BD"),
        8: ("#FBB4AE", "#B3CDE3", "#CCEBC5", "#DECBE4", "#FED9A6", "#FFFFCC", "#E5D8BD", "#FDDAEC"),
        9: ("#FBB4AE", "#B3CDE3", "#CCEBC5", "#DECBE4", "#FED9A6", "#FFFFCC", "#E5D8BD", "#FDDAEC", "#F2F2F2"),
    },
    "Pastel2": {
        3: ("#B3E2CD", "#FDCDAC", "#CBD5E8"),
        4: ("#B3E2CD", "#FDCDAC", "#CBD5E8", "#F4CAE4"),
        5: ("#B3E2CD", "#FDCDAC", "#CBD5E8", "#F4CAE4", "#E6F5C9"),
        6: ("#B3E2CD", "#FDCDAC", "#CBD5E8", "#F4CAE4", "#E6F5C9", "#FFF2AE"),
        7: ("#B3E2CD", "#FDCDAC", "#CBD5E8", "#F4CAE4", "#E6F5C9", "#FFF2AE", "#F1E2CC"),
        8: ("#B3E2CD", "#FDCDAC", "#CBD5E8", "#F4CAE4", "#E6F5C9", "#FFF2AE", "#F1E2CC", "#CCCCCC"),
    },
    "Set1": {
        3: ("#E41A1C", "#377EB8", "#4DAF4A"),
        4: ("#E41A1C", "#377EB8", "#4DAF4A", "#984EA3"),
        5: ("#E41A1C", "#377EB8", "#4DAF4A", "#984EA3", "#FF7F00"),
        6: ("#E41A1C", "#377EB8", "#4DAF4A", "#984EA3", "#FF7F00", "#FFFF33"),
        7: ("#E41A1C", "#377EB8", "#4DAF4A", "#984EA3", "#FF7F00", "#FFFF33", "#A65628"),
        8: ("#E41A1C", "#377EB8", "#4DAF4A", "#984EA3", "#FF7F00", "#FFFF33", "#A65628", "#F781BF"),
        9: ("#E41A1C", "#377EB8", "#4DAF4A", "#984EA3", "#FF7F00", "#FFFF33", "#A65628", "#F781BF", "#999999"),
    },
    "Set2": {
        3: ("#66C2A5", "#FC8D62", "#8DA0CB"),
        4: ("#66C2A5", "#FC8D62", "#8DA0CB", "#E78AC3"),
        5: ("#66C2A5", "#FC8D62", "#8DA0CB", "#E78AC3", "#A6D854"),
        6: ("#66C2A5", "#FC8D62", "#8DA0CB", "#E78AC3", "#A6D854", "#FFD92F"),
        7: ("#66C2A5", "#FC8D62", "#8DA0CB", "#E78AC3", "#A6D854", "#FFD92F", "#E5C494"),
        8: ("#66C2A5", "#FC8D62", "#8DA0CB", "#E78AC3", "#A6D854", "#FFD92F", "#E5C494", "#B3B3B3"),
    },
    "Set3": {
        3: ("#8DD3C7", "#FFFFB3", "#BEBADA"),
        4: ("#8DD3C7", "#FFFFB3", "#BEBADA", "#FB8072"),
        5: ("#8DD3C7", "#FFFFB3", "#BEBADA", "#FB8072", "#80B1D3"),
        6: ("#8DD3C7", "#FFFFB3", "#BEBADA", "#FB8072", "#80B1D3", "#FDB462"),
        7: ("#8DD3C7", "#FFFFB3", "#BEBADA", "#FB8072", "#80B1D3", "#FDB462", "#B3DE69"),
        8: ("#8DD3C7", "#FFFFB3", "#BEBADA", "#FB8072", "#80B1D3", "#FDB462", "#B3DE69", "#FCCDE5"),
        9: ("#8DD3C7", "#FFFFB3", "#BEBADA", "#FB8072", "#80B1D3", "#FDB462", "#B3DE69", "#FCCDE5", "#D9D9D9"),
        10: ("#8DD3C7", "#FFFFB3", "#BEBADA", "#FB8072", "#80B1D3", "#FDB462", "#B3DE69", "#FCCDE5", "#D9D9D9", "#BC80BD"),
        11: ("#8DD3C7", "#FFFFB3", "#BEBADA", "#FB8072", "#80B1D3", "#FDB462", "#B3DE69", "#FCCDE5", "#D9D9D9", "#BC80BD", "#CCEBC5"),
        12: ("#8DD3C7", "#FFFFB3", "#BEBADA", "#FB8072", "#80B1D3", "#FDB462", "#B3DE69", "#FCCDE5", "#D9D9D9", "#BC80BD", "#CCEBC5", "#FFED6F"),
    },
    "Blues": {
        3: ("#DEEBF7", "#9ECAE1", "#3182BD"),
        4: ("#EFF3FF", "#BDD7E7", "#6BAED6", "#2171B5"),
        5: ("#EFF3FF", "#BDD7E7", "#6BAED6", "#3182BD", "#08519C"),
        6: ("#EFF3FF", "#C6DBEF", "#9ECAE1", "#6BAED6", "#3182BD", "#08519C"),
        7: ("#EFF3FF", "#C6DBEF", "#9ECAE1", "#6BAED6", "#4292C6", "#2171B5", "#084594"),
        8: ("#F7FBFF", "#DEEBF7", "#C6DBEF", "#9ECAE1", "#6BAED6", "#4292C6", "#2171B5", "#084594"),
        9: ("#F7FBFF", "#DEEBF7", "#C6DBEF", "#9ECAE1", "#6BAED6", "#4292C6", "#2171B5", "#08519C", "#08306B"),
    },
    "BuGn": {
        3: ("#E5F5F9", "#99D8C9", "#2CA25F"),
        4: ("#EDF8FB", "#B2E2E2", "#66C2A4", "#238B45"),
        5: ("#EDF8FB", "#B2E2E2", "#66C2A4", "#2CA25F", "#006D2C"),
        6: ("#EDF8FB", "#CCECE6", "#99D8C9", "#66C2A4", "#2CA25F", "#006D2C"),
        7: ("#EDF8FB", "#CCECE6", "#99D8C9", "#66C2A4", "#41AE76", "#238B45", "#005824"),
        8: ("#F7FCFD", "#E5F5F9", "#CCECE6", "#99D8C9", "#66C2A4", "#41AE76", "#238B45", "#005824"),
        9: ("#F7FCFD", "#E5F5F9", "#CCECE6", "#99D8C9", "#66C2A4", "#41AE76", "#238B45", "#006D2C", "#00441B"),
    },
    "BuPu": {
        3: ("#E0ECF4", "#9EBCDA", "#8856A7"),
        4: ("#EDF8FB", "#B3CDE3", "#8C96C6", "#88419D"),
        5: ("#EDF8FB", "#B3CDE3", "#8C96C6", "#8856A7", "#810F7C"),
        6: ("#EDF8FB", "#BFD3E6", "#9EBCDA", "#8C96C6", "#8856A7", "#810F7C"),
        7: ("#EDF8FB", "#BFD3E6", "#9EBCDA", "#8C96C6", "#8C6BB1", "#88419D", "#6E016B"),
        8: ("#F7FCFD", "#E0ECF4", "#BFD3E6", "#9EBCDA", "#8C96C6", "#8C6BB1", "#88419D", "#6E016B"),
        9: ("#F7FCFD", "#E0ECF4", "#BFD3E6", "#9EBCDA", "#8C96C6", "#8C6BB1", "#88419D", "#810F7C", "#4D004B"),
    },
    "GnBu": {
        3: ("#E0F3DB", "#A8DDB5", "#43A2CA"),
        4: ("#F0F9E8", "#BAE4BC", "#7BCCC4", "#2B8CBE"),
        5: ("#F0F9E8", "#BAE4BC", "#7BCCC4", "#43A2CA", "#0868AC"),
        6: ("#F0F9E8", "#CCEBC5", "#A8DDB5", "#7BCCC4", "#43A2CA", "#0868AC"),
        7: ("#F0F9E8", "#CCEBC5", "#A8DDB5", "#7BCCC4", "#4EB3D3", "#2B8CBE", "#08589E"),
        8: ("#F7FCF0", "#E0F3DB", "#CCEBC5", "#A8DDB5", "#7BCCC4", "#4EB3D3", "#2B8CBE", "#08589E"),
        9: ("#F7FCF0", "#E0F3DB", "#CCEBC5", "#A8DDB5", "#7BCCC4", "#4EB3D3", "#2B8CBE", "#0868AC", "#084081"),
    },
    "Greens": {
        3: ("#E5F5E0", "#A1D99B", "#31A354"),
        4: ("#EDF8E9", "#BAE4B3", "#74C476", "#238B45"),
        5: ("#EDF8E9", "#BAE4B3", "#74C476", "#31A354", "#006D2C"),
        6: ("#EDF8E9", "#C7E9C0", "#A1D99B", "#74C476", "#31A354", "#006D2C"),
        7: ("#EDF8E9", "#C7E9C0", "#A1D99B", "#74C476", "#41AB5D", "#238B45", "#005A32"),
        8: ("#F7FCF5", "#E5F5E0", "#C7E9C0", "#A1D99B", "#74C476", "#41AB5D", "#238B45", "#005A32"),
        9: ("#F7FCF5", "#E5F5E0", "#C7E9C0", "#A1D99B", "#74C476", "#41AB5D", "#238B45", "#006D2C", "#00441B"),
    },
    "Greys": {
        3: ("#F0F0F0", "#BDBDBD", "#636363"),
        4: ("#F7F7F7", "#CCCCCC", "#969696", "#525252"),
        5: ("#F7F7F7", "#CCCCCC", "#969696", "#636363", "#252525"),
        6: ("#F7F7F7", "#D9D9D9", "#BDBDBD", "#969696", "#636363", "#252525"),
        7: ("#F7F7F7", "#D9D9D9", "#BDBDBD", "#969696", "#737373", "#525252", "#252525"),
        8: ("#FFFFFF", "#F0F0F0", "#D9D9D9", "#BDBDBD", "#969696", "#737373", "#525252", "#252525"),
        9: ("#FFFFFF", "#F0F0F0", "#D9D9D9", "#BDBDBD", "#969696", "#737373", "#525252", "#252525", "#000000"),
    },
    "Oranges": {
        3: ("#FEE6CE", "#FDAE6B", "#E6550D"),
        4: ("#FEEDDE", "#FDBE85", "#FD8D3C", "#D94701"),
        5: ("#FEEDDE", "#FDBE85", "#FD8D3C", "#E6550D", "#A63603"),
        6: ("#FEEDDE", "#FDD0A2", "#FDAE6B", "#FD8D3C", "#E6550D", "#A63603"),
        7: ("#FEEDDE", "#FDD0A2", "#FDAE6B", "#FD8D3C", "#F16913", "#D94801", "#8C2D04"),
        8: ("#FFF5EB", "#FEE6CE", "#FDD0A2", "#FDAE6B", "#FD8D3C", "#F16913", "#D94801", "#8C2D04"),
        9: ("#FFF5EB", "#FEE6CE", "#FDD0A2", "#FDAE6B", "#FD8D3C", "#F16913", "#D94801", "#A63603", "#7F2704"),
    },
    "OrRd": {
        3: ("#FEE8C8", "#FDBB84", "#E34A33"),
        4: ("#FEF0D9", "#FDCC8A", "#FC8D59", "#D7301F"),
        5: ("#FEF0D9", "#FDCC8A", "#FC8D59", "#E34A33", "#B30000"),
        6: ("#FEF0D9", "#FDD49E", "#FDBB84", "#FC8D59", "#E34A33", "#B30000"),
        7: ("#FEF0D9", "#FDD49E", "#FDBB84", "#FC8D59", "#EF6548", "#D7301F", "#990000"),
        8: ("#FFF7EC", "#FEE8C8", "#FDD49E", "#FDBB84", "#FC8D59", "#EF6548", "#D7301F", "#990000"),
        9: ("#FFF7EC", "#FEE8C8", "#FDD49E", "#FDBB84", "#FC8D59", "#EF6548", "#D7301F", "#B30000", "#7F0000"),
    },
    "PuBu": {
        3: ("#ECE7F2", "#A6BDDB", "#2B8CBE"),
        4: ("#F1EEF6", "#BDC9E1", "#74A9CF", "#0570B0"),
        5: ("#F1EEF6", "#BDC9E1", "#74A9CF", "#2B8CBE", "#045A8D"),
        6: ("#F1EEF6", "#D0D1E6", "#A6BDDB", "#74A9CF", "#2B8CBE", "#045A8D"),
        7: ("#F1EEF6", "#D0D1E6", "#A6BDDB", "#74A9CF", "#3690C0", "#0570B0", "#034E7B"),
        8: ("#FFF7FB", "#ECE7F2", "#D0D1E6", "#A6BDDB", "#74A9CF", "#3690C0", "#0570B0", "#034E7B"),
        9: ("#FFF7FB", "#ECE7F2", "#D0D1E6", "#A6BDDB", "#74A9CF", "#3690C0", "#0570B0", "#045A8D", "#023858"),
    },
    "PuBuGn": {
        3: ("#ECE2F0", "#A6BDDB", "#1C9099"),
        4: ("#F6EFF7", "#BDC9E1", "#67A9CF", "#02818A"),
        5: ("#F6EFF7", "#BDC9E1", "#67A9CF", "#1C9099", "#016C59"),
        6: ("#F6EFF7", "#D0D1E6", "#A6BDDB", "#67A9CF", "#1C9099", "#016C59"),
        7: ("#F6EFF7", "#D0D1E6", "#A6BDDB", "#67A9CF", "#3690C0", "#02818A", "#016450"),
        8: ("#FFF7FB", "#ECE2F0", "#D0D1E6", "#A6BDDB", "#67A9CF", "#3690C0", "#02818A", "#016450"),
        9: ("#FFF7FB", "#ECE2F0", "#D0D1E6", "#A6BDDB", "#67A9CF", "#3690C0", "#02818A", "#016C59", "#014636"),
    },
    "PuRd": {
        3: ("#E7E1EF", "#C994C7", "#DD1C77"),
        4: ("#F1EEF6", "#D7B5D8", "#DF65B0", "#CE1256"),
        5: ("#F1EEF6", "#D7B5D8", "#DF65B0", "#DD1C77", "#980043"),
        6: ("#F1EEF6", "#D4B9DA", "#C994C7", "#DF65B0", "#DD1C77", "#980043"),
        7: ("#F1EEF6", "#D4B9DA", "#C994C7", "#DF65B0", "#E7298A", "#CE1256", "#91003F"),
        8: ("#F7F4F9", "#E7E1EF", "#D4B9DA", "#C994C7", "#DF65B0", "#E7298A", "#CE1256", "#91003F"),
        9: ("#F7F4F9", "#E7E1EF", "#D4B9DA", "#C994C7", "#DF65B0", "#E7298A", "#CE1256", "#980043", "#67001F"),
    },
    "Purples": {
        3: ("#EFEDF5", "#BCBDDC", "#756BB1"),
        4: ("#F2F0F7", "#CBC9E2", "#9E9AC8", "#6A51A3"),
        5: ("#F2F0F7", "#CBC9E2", "#9E9AC8", "#756BB1", "#54278F"),
        6: ("#F2F0F7", "#DADAEB", "#BCBDDC", "#9E9AC8", "#756BB1", "#54278F"),
        7: ("#F2F0F7", "#DADAEB", "#BCBDDC", "#9E9AC8", "#807DBA", "#6A51A3", "#4A1486"),
        8: ("#FCFBFD", "#EFEDF5", "#DADAEB", "#BCBDDC", "#9E9AC8", "#807DBA", "#6A51A3", "#4A1486"),
        9: ("#FCFBFD", "#EFEDF5", "#DADAEB", "#BCBDDC", "#9E9AC8", "#807DBA", "#6A51A3", "#54278F", "#3F007D"),
    },
    "RdPu": {
        3: ("#FDE0DD", "#FA9FB5", "#C51B8A"),
        4: ("#FEEBE2", "#FBB4B9", "#F768A1", "#AE017E"),
        5: ("#FEEBE2", "#FBB4B9", "#F768A1", "#C51B8A", "#7A0177"),
        6: ("#FEEBE2", "#FCC5C0", "#FA9FB5", "#F768A1", "#C51B8A", "#7A0177"),
        7: ("#FEEBE2", "#FCC5C0", "#FA9FB5", "#F768A1", "#DD3497", "#AE017E", "#7A0177"),
        8: ("#FFF7F3", "#FDE0DD", "#FCC5C0", "#FA9FB5", "#F768A1", "#DD3497", "#AE017E", "#7A0177"),
        9: ("#FFF7F3", "#FDE0DD", "#FCC5C0", "#FA9FB5", "#F768A1", "#DD3497", "#AE017E", "#7A0177", "#49006A"),
    },
    "Reds": {
        3: ("#FEE0D2", "#FC9272", "#DE2D26"),
        4: ("#FEE5D9", "#FCAE91", "#FB6A4A", "#CB181D"),
        5: ("#FEE5D9", "#FCAE91", "#FB6A4A", "#DE2D26", "#A50F15"),
        6: ("#FEE5D9", "#FCBBA1", "#FC9272", "#FB6A4A", "#DE2D26", "#A50F15"),
        7: ("#FEE5D9", "#FCBBA1", "#FC9272", "#FB6A4A", "#EF3B2C", "#CB181D", "#99000D"),
        8: ("#FFF5F0", "#FEE0D2", "#FCBBA1", "#FC9272", "#FB6A4A", "#EF3B2C", "#CB181D", "#99000D"),
        9: ("#FFF5F0", "#FEE0D2", "#FCBBA1", "#FC9272", "#FB6A4A", "#EF3B2C", "#CB181D", "#A50F15", "#67000D"),
    },
    "YlGn": {
        3: ("#F7FCB9", "#ADDD8E", "#31A354"),
        4: ("#FFFFCC", "#C2E699", "#78C679", "#238443"),
        5: ("#FFFFCC", "#C2E699", "#78C679", "#31A354", "#006837"),
        6: ("#FFFFCC", "#D9F0A3", "#ADDD8E", "#78C679", "#31A354", "#006837"),
        7: ("#FFFFCC", "#D9F0A3", "#ADDD8E", "#78C679", "#41AB5D", "#238443", "#005A32"),
        8: ("#FFFFE5", "#F7FCB9", "#D9F0A3", "#ADDD8E", "#78C679", "#41AB5D", "#238B43", "#005A32"),
        9: ("#FFFFE5", "#F7FCB9", "#D9F0A3", "#ADDD8E", "#78C679", "#41AB5D", "#238443", "#006837", "#004529"),
    },
    "YlGnBu": {
        3: ("#EDF8B1", "#7FCDBB", "#2C7FB8"),
        4: ("#FFFFCC", "#A1DAB4", "#41B6C4", "#225EA8"),
        5: ("#FFFFCC", "#A1DAB4", "#41B6C4", "#2C7FB8", "#253494"),
        6: ("#FFFFCC", "#C7E9B4", "#7FCDBB", "#41B6C4", "#2C7FB8", "#253494"),
        7: ("#FFFFCC", "#C7E9B4", "#7FCDBB", "#41B6C4", "#1D91C0", "#225EA8", "#0C2C84"),
        8: ("#FFFFD9", "#EDF8B1", "#C7E9B4", "#7FCDBB", "#41B6C4", "#1D91C0", "#225EA8", "#0C2C84"),
        9: ("#FFFFD9", "#EDF8B1", "#C7E9B4", "#7FCDBB", "#41B6C4", "#1D91C0", "#225EA8", "#253494", "#081D58"),
    },
    "YlOrBr": {
        3: ("#FFF7BC", "#FEC44F", "#D95F0E"),
        4: ("#FFFFD4", "#FED98E", "#FE9929", "#CC4C02"),
        5: ("#FFFFD4", "#FED98E", "#FE9929", "#D95F0E", "#993404"),
        6: ("#FFFFD4", "#FEE391", "#FEC44F", "#FE9929", "#D95F0E", "#993404"),
        7: ("#FFFFD4", "#FEE391", "#FEC44F", "#FE9929", "#EC7014", "#CC4C02", "#8C2D04"),
        8: ("#FFFFE5", "#FFF7BC", "#FEE391", "#FEC44F", "#FE9929", "#EC7014", "#CC4C02", "#8C2D04"),
        9: ("#FFFFE5", "#FFF7BC", "#FEE391", "#FEC44F", "#FE9929", "#EC7014", "#CC4C02", "#993404", "#662506"),
    },
    "YlOrRd": {
        3: ("#FFEDA0", "#FEB24C", "#F03B20"),
        4: ("#FFFFB2", "#FECC5C", "#FD8D3C", "#E31A1C"),
        5: ("#FFFFB2", "#FECC5C", "#FD8D3C", "#F03B20", "#BD0026"),
        6: ("#FFFFB2", "#FED976", "#FEB24C", "#FD8D3C", "#F03B20", "#BD0026"),
        7: ("#FFFFB2", "#FED976", "#FEB24C", "#FD8D3C", "#FC4E2A", "#E31A1C", "#B10026"),
        8: ("#FFFFCC", "#FFEDA0", "#FED976", "#FEB24C", "#FD8D3C", "#FC4E2A", "#E31A1C", "#B10026"),
        9: ("#FFFFCC", "#FFEDA0", "#FED976", "#FEB24C", "#FD8D3C", "#FC4E2A", "#E31A1C", "#BD0026", "#800026"),
    },
}

# Exact R grDevices::colors() hex table (excluding grey0..100 / gray0..100 which are generated)
_R_NAMED_COLORS: dict[str, str] = {
    "white": "#FFFFFF", "aliceblue": "#F0F8FF", "antiquewhite": "#FAEBD7",
    "antiquewhite1": "#FFEFDB", "antiquewhite2": "#EEDFCC", "antiquewhite3": "#CDC0B0",
    "antiquewhite4": "#8B8378", "aquamarine": "#7FFFD4", "aquamarine1": "#7FFFD4",
    "aquamarine2": "#76EEC6", "aquamarine3": "#66CDAA", "aquamarine4": "#458B74",
    "azure": "#F0FFFF", "azure1": "#F0FFFF", "azure2": "#E0EEEE", "azure3": "#C1CDCD",
    "azure4": "#838B8B", "beige": "#F5F5DC", "bisque": "#FFE4C4", "bisque1": "#FFE4C4",
    "bisque2": "#EED5B7", "bisque3": "#CDB79E", "bisque4": "#8B7D6B", "black": "#000000",
    "blanchedalmond": "#FFEBCD", "blue": "#0000FF", "blue1": "#0000FF", "blue2": "#0000EE",
    "blue3": "#0000CD", "blue4": "#00008B", "blueviolet": "#8A2BE2", "brown": "#A52A2A",
    "brown1": "#FF4040", "brown2": "#EE3B3B", "brown3": "#CD3333", "brown4": "#8B2323",
    "burlywood": "#DEB887", "burlywood1": "#FFD39B", "burlywood2": "#EEC591",
    "burlywood3": "#CDAA7D", "burlywood4": "#8B7355", "cadetblue": "#5F9EA0",
    "cadetblue1": "#98F5FF", "cadetblue2": "#8EE5EE", "cadetblue3": "#7AC5CD",
    "cadetblue4": "#53868B", "chartreuse": "#7FFF00", "chartreuse1": "#7FFF00",
    "chartreuse2": "#76EE00", "chartreuse3": "#66CD00", "chartreuse4": "#458B00",
    "chocolate": "#D2691E", "chocolate1": "#FF7F24", "chocolate2": "#EE7621",
    "chocolate3": "#CD661D", "chocolate4": "#8B4513", "coral": "#FF7F50", "coral1": "#FF7256",
    "coral2": "#EE6A50", "coral3": "#CD5B45", "coral4": "#8B3E2F", "cornflowerblue": "#6495ED",
    "cornsilk": "#FFF8DC", "cornsilk1": "#FFF8DC", "cornsilk2": "#EEE8CD", "cornsilk3": "#CDC8B1",
    "cornsilk4": "#8B8878", "cyan": "#00FFFF", "cyan1": "#00FFFF", "cyan2": "#00EEEE",
    "cyan3": "#00CDCD", "cyan4": "#008B8B", "darkblue": "#00008B", "darkcyan": "#008B8B",
    "darkgoldenrod": "#B8860B", "darkgoldenrod1": "#FFB90F", "darkgoldenrod2": "#EEAD0E",
    "darkgoldenrod3": "#CD950C", "darkgoldenrod4": "#8B6508", "darkgray": "#A9A9A9",
    "darkgreen": "#006400", "darkgrey": "#A9A9A9", "darkkhaki": "#BDB76B",
    "darkmagenta": "#8B008B", "darkolivegreen": "#556B2F", "darkolivegreen1": "#CAFF70",
    "darkolivegreen2": "#BCEE68", "darkolivegreen3": "#A2CD5A", "darkolivegreen4": "#6E8B3D",
    "darkorange": "#FF8C00", "darkorange1": "#FF7F00", "darkorange2": "#EE7600",
    "darkorange3": "#CD6600", "darkorange4": "#8B4500", "darkorchid": "#9932CC",
    "darkorchid1": "#BF3EFF", "darkorchid2": "#B23AEE", "darkorchid3": "#9A32CD",
    "darkorchid4": "#68228B", "darkred": "#8B0000", "darksalmon": "#E9967A",
    "darkseagreen": "#8FBC8F", "darkseagreen1": "#C1FFC1", "darkseagreen2": "#B4EEB4",
    "darkseagreen3": "#9BCD9B", "darkseagreen4": "#698B69", "darkslateblue": "#483D8B",
    "darkslategray": "#2F4F4F", "darkslategray1": "#97FFFF", "darkslategray2": "#8DEEEE",
    "darkslategray3": "#79CDCD", "darkslategray4": "#528B8B", "darkslategrey": "#2F4F4F",
    "darkturquoise": "#00CED1", "darkviolet": "#9400D3", "deeppink": "#FF1493",
    "deeppink1": "#FF1493", "deeppink2": "#EE1289", "deeppink3": "#CD1076", "deeppink4": "#8B0A50",
    "deepskyblue": "#00BFFF", "deepskyblue1": "#00BFFF", "deepskyblue2": "#00B2EE",
    "deepskyblue3": "#009ACD", "deepskyblue4": "#00688B", "dimgray": "#696969",
    "dimgrey": "#696969", "dodgerblue": "#1E90FF", "dodgerblue1": "#1E90FF",
    "dodgerblue2": "#1C86EE", "dodgerblue3": "#1874CD", "dodgerblue4": "#104E8B",
    "firebrick": "#B22222", "firebrick1": "#FF3030", "firebrick2": "#EE2C2C",
    "firebrick3": "#CD2626", "firebrick4": "#8B1A1A", "floralwhite": "#FFFAF0",
    "forestgreen": "#228B22", "gainsboro": "#DCDCDC", "ghostwhite": "#F8F8FF", "gold": "#FFD700",
    "gold1": "#FFD700", "gold2": "#EEC900", "gold3": "#CDAD00", "gold4": "#8B7500",
    "goldenrod": "#DAA520", "goldenrod1": "#FFC125", "goldenrod2": "#EEB422",
    "goldenrod3": "#CD9B1D", "goldenrod4": "#8B6914", "gray": "#BEBEBE", "green": "#00FF00",
    "green1": "#00FF00", "green2": "#00EE00", "green3": "#00CD00", "green4": "#008B00",
    "greenyellow": "#ADFF2F", "grey": "#BEBEBE", "honeydew": "#F0FFF0", "honeydew1": "#F0FFF0",
    "honeydew2": "#E0EEE0", "honeydew3": "#C1CDC1", "honeydew4": "#838B83", "hotpink": "#FF69B4",
    "hotpink1": "#FF6EB4", "hotpink2": "#EE6AA7", "hotpink3": "#CD6090", "hotpink4": "#8B3A62",
    "indianred": "#CD5C5C", "indianred1": "#FF6A6A", "indianred2": "#EE6363",
    "indianred3": "#CD5555", "indianred4": "#8B3A3A", "ivory": "#FFFFF0", "ivory1": "#FFFFF0",
    "ivory2": "#EEEEE0", "ivory3": "#CDCDC1", "ivory4": "#8B8B83", "khaki": "#F0E68C",
    "khaki1": "#FFF68F", "khaki2": "#EEE685", "khaki3": "#CDC673", "khaki4": "#8B864E",
    "lavender": "#E6E6FA", "lavenderblush": "#FFF0F5", "lavenderblush1": "#FFF0F5",
    "lavenderblush2": "#EEE0E5", "lavenderblush3": "#CDC1C5", "lavenderblush4": "#8B8386",
    "lawngreen": "#7CFC00", "lemonchiffon": "#FFFACD", "lemonchiffon1": "#FFFACD",
    "lemonchiffon2": "#EEE9BF", "lemonchiffon3": "#CDC9A5", "lemonchiffon4": "#8B8970",
    "lightblue": "#ADD8E6", "lightblue1": "#BFEFFF", "lightblue2": "#B2DFEE",
    "lightblue3": "#9AC0CD", "lightblue4": "#68838B", "lightcoral": "#F08080",
    "lightcyan": "#E0FFFF", "lightcyan1": "#E0FFFF", "lightcyan2": "#D1EEEE",
    "lightcyan3": "#B4CDCD", "lightcyan4": "#7A8B8B", "lightgoldenrod": "#EEDD82",
    "lightgoldenrod1": "#FFEC8B", "lightgoldenrod2": "#EEDC82", "lightgoldenrod3": "#CDBE70",
    "lightgoldenrod4": "#8B814C", "lightgoldenrodyellow": "#FAFAD2", "lightgray": "#D3D3D3",
    "lightgreen": "#90EE90", "lightgrey": "#D3D3D3", "lightpink": "#FFB6C1",
    "lightpink1": "#FFAEB9", "lightpink2": "#EEA2AD", "lightpink3": "#CD8C95",
    "lightpink4": "#8B5F65", "lightsalmon": "#FFA07A", "lightsalmon1": "#FFA07A",
    "lightsalmon2": "#EE9572", "lightsalmon3": "#CD8162", "lightsalmon4": "#8B5742",
    "lightseagreen": "#20B2AA", "lightskyblue": "#87CEFA", "lightskyblue1": "#B0E2FF",
    "lightskyblue2": "#A4D3EE", "lightskyblue3": "#8DB6CD", "lightskyblue4": "#607B8B",
    "lightslateblue": "#8470FF", "lightslategray": "#778899", "lightslategrey": "#778899",
    "lightsteelblue": "#B0C4DE", "lightsteelblue1": "#CAE1FF", "lightsteelblue2": "#BCD2EE",
    "lightsteelblue3": "#A2B5CD", "lightsteelblue4": "#6E7B8B", "lightyellow": "#FFFFE0",
    "lightyellow1": "#FFFFE0", "lightyellow2": "#EEEED1", "lightyellow3": "#CDCDB4",
    "lightyellow4": "#8B8B7A", "limegreen": "#32CD32", "linen": "#FAF0E6", "magenta": "#FF00FF",
    "magenta1": "#FF00FF", "magenta2": "#EE00EE", "magenta3": "#CD00CD", "magenta4": "#8B008B",
    "maroon": "#B03060", "maroon1": "#FF34B3", "maroon2": "#EE30A7", "maroon3": "#CD2990",
    "maroon4": "#8B1C62", "mediumaquamarine": "#66CDAA", "mediumblue": "#0000CD",
    "mediumorchid": "#BA55D3", "mediumorchid1": "#E066FF", "mediumorchid2": "#D15FEE",
    "mediumorchid3": "#B452CD", "mediumorchid4": "#7A378B", "mediumpurple": "#9370DB",
    "mediumpurple1": "#AB82FF", "mediumpurple2": "#9F79EE", "mediumpurple3": "#8968CD",
    "mediumpurple4": "#5D478B", "mediumseagreen": "#3CB371", "mediumslateblue": "#7B68EE",
    "mediumspringgreen": "#00FA9A", "mediumturquoise": "#48D1CC", "mediumvioletred": "#C71585",
    "midnightblue": "#191970", "mintcream": "#F5FFFA", "mistyrose": "#FFE4E1",
    "mistyrose1": "#FFE4E1", "mistyrose2": "#EED5D2", "mistyrose3": "#CDB7B5",
    "mistyrose4": "#8B7D7B", "moccasin": "#FFE4B5", "navajowhite": "#FFDEAD",
    "navajowhite1": "#FFDEAD", "navajowhite2": "#EECFA1", "navajowhite3": "#CDB38B",
    "navajowhite4": "#8B795E", "navy": "#000080", "navyblue": "#000080", "oldlace": "#FDF5E6",
    "olivedrab": "#6B8E23", "olivedrab1": "#C0FF3E", "olivedrab2": "#B3EE3A",
    "olivedrab3": "#9ACD32", "olivedrab4": "#698B22", "orange": "#FFA500", "orange1": "#FFA500",
    "orange2": "#EE9A00", "orange3": "#CD8500", "orange4": "#8B5A00", "orangered": "#FF4500",
    "orangered1": "#FF4500", "orangered2": "#EE4000", "orangered3": "#CD3700",
    "orangered4": "#8B2500", "orchid": "#DA70D6", "orchid1": "#FF83FA", "orchid2": "#EE7AE9",
    "orchid3": "#CD69C9", "orchid4": "#8B4789", "palegoldenrod": "#EEE8AA", "palegreen": "#98FB98",
    "palegreen1": "#9AFF9A", "palegreen2": "#90EE90", "palegreen3": "#7CCD7C",
    "palegreen4": "#548B54", "paleturquoise": "#AFEEEE", "paleturquoise1": "#BBFFFF",
    "paleturquoise2": "#AEEEEE", "paleturquoise3": "#96CDCD", "paleturquoise4": "#668B8B",
    "palevioletred": "#DB7093", "palevioletred1": "#FF82AB", "palevioletred2": "#EE799F",
    "palevioletred3": "#CD6889", "palevioletred4": "#8B475D", "papayawhip": "#FFEFD5",
    "peachpuff": "#FFDAB9", "peachpuff1": "#FFDAB9", "peachpuff2": "#EECBAD",
    "peachpuff3": "#CDAF95", "peachpuff4": "#8B7765", "peru": "#CD853F", "pink": "#FFC0CB",
    "pink1": "#FFB5C5", "pink2": "#EEA9B8", "pink3": "#CD919E", "pink4": "#8B636C",
    "plum": "#DDA0DD", "plum1": "#FFBBFF", "plum2": "#EEAEEE", "plum3": "#CD96CD",
    "plum4": "#8B668B", "powderblue": "#B0E0E6", "purple": "#A020F0", "purple1": "#9B30FF",
    "purple2": "#912CEE", "purple3": "#7D26CD", "purple4": "#551A8B", "red": "#FF0000",
    "red1": "#FF0000", "red2": "#EE0000", "red3": "#CD0000", "red4": "#8B0000",
    "rosybrown": "#BC8F8F", "rosybrown1": "#FFC1C1", "rosybrown2": "#EEB4B4",
    "rosybrown3": "#CD9B9B", "rosybrown4": "#8B6969", "royalblue": "#4169E1",
    "royalblue1": "#4876FF", "royalblue2": "#436EEE", "royalblue3": "#3A5FCD",
    "royalblue4": "#27408B", "saddlebrown": "#8B4513", "salmon": "#FA8072", "salmon1": "#FF8C69",
    "salmon2": "#EE8262", "salmon3": "#CD7054", "salmon4": "#8B4C39", "sandybrown": "#F4A460",
    "seagreen": "#2E8B57", "seagreen1": "#54FF9F", "seagreen2": "#4EEE94", "seagreen3": "#43CD80",
    "seagreen4": "#2E8B57", "seashell": "#FFF5EE", "seashell1": "#FFF5EE", "seashell2": "#EEE5DE",
    "seashell3": "#CDC5BF", "seashell4": "#8B8682", "sienna": "#A0522D", "sienna1": "#FF8247",
    "sienna2": "#EE7942", "sienna3": "#CD6839", "sienna4": "#8B4726", "skyblue": "#87CEEB",
    "skyblue1": "#87CEFF", "skyblue2": "#7EC0EE", "skyblue3": "#6CA6CD", "skyblue4": "#4A708B",
    "slateblue": "#6A5ACD", "slateblue1": "#836FFF", "slateblue2": "#7A67EE",
    "slateblue3": "#6959CD", "slateblue4": "#473C8B", "slategray": "#708090",
    "slategray1": "#C6E2FF", "slategray2": "#B9D3EE", "slategray3": "#9FB6CD",
    "slategray4": "#6C7B8B", "slategrey": "#708090", "snow": "#FFFAFA", "snow1": "#FFFAFA",
    "snow2": "#EEE9E9", "snow3": "#CDC9C9", "snow4": "#8B8989", "springgreen": "#00FF7F",
    "springgreen1": "#00FF7F", "springgreen2": "#00EE76", "springgreen3": "#00CD66",
    "springgreen4": "#008B45", "steelblue": "#4682B4", "steelblue1": "#63B8FF",
    "steelblue2": "#5CACEE", "steelblue3": "#4F94CD", "steelblue4": "#36648B", "tan": "#D2B48C",
    "tan1": "#FFA54F", "tan2": "#EE9A49", "tan3": "#CD853F", "tan4": "#8B5A2B",
    "thistle": "#D8BFD8", "thistle1": "#FFE1FF", "thistle2": "#EED2EE", "thistle3": "#CDB5CD",
    "thistle4": "#8B7B8B", "tomato": "#FF6347", "tomato1": "#FF6347", "tomato2": "#EE5C42",
    "tomato3": "#CD4F39", "tomato4": "#8B3626", "turquoise": "#40E0D0", "turquoise1": "#00F5FF",
    "turquoise2": "#00E5EE", "turquoise3": "#00C5CD", "turquoise4": "#00868B", "violet": "#EE82EE",
    "violetred": "#D02090", "violetred1": "#FF3E96", "violetred2": "#EE3A8C",
    "violetred3": "#CD3278", "violetred4": "#8B2252", "wheat": "#F5DEB3", "wheat1": "#FFE7BA",
    "wheat2": "#EED8AE", "wheat3": "#CDBA96", "wheat4": "#8B7E66", "whitesmoke": "#F5F5F5",
    "yellow": "#FFFF00", "yellow1": "#FFFF00", "yellow2": "#EEEE00", "yellow3": "#CDCD00",
    "yellow4": "#8B8B00", "yellowgreen": "#9ACD32",
}
for _gi in range(101):
    _gv = 127 if _gi == 50 else (229 if _gi == 90 else int(math.floor(255 * _gi / 100 + 0.5)))
    _gh = f"#{_gv:02X}{_gv:02X}{_gv:02X}"
    _R_NAMED_COLORS[f"grey{_gi}"] = _gh
    _R_NAMED_COLORS[f"gray{_gi}"] = _gh

# Sequential and diverging base colour stops from openColours.R
_SEQ_DIV_STOPS: dict[str, tuple[tuple[str, ...], str]] = {
    "default": (
        ("#5E4FA2", "#3288BD", "#66C2A5", "#ABDDA4", "#E6F598", "#FFFFBF", "#FEE08B", "#FDAE61", "#F46D43", "#D53E4F", "#9E0142"),
        "spline",
    ),
    "heat": (
        ("#FFFFCC", "#FFEDA0", "#FED976", "#FEB24C", "#FD8D3C", "#FC4E2A", "#E31A1C", "#BD0026", "#800026"),
        "spline",
    ),
    "increment": (
        ("#B0FFF1", "#9CFFC7", "#87FF8E", "#A0FF73", "#B4FF69", "#CCFF60", "#E7FF56", "#FFF84D", "#FFCB46", "#FF9C40", "#FF6939", "#FF3333", "#CC1B62", "#990A7C", "#520066"),
        "linear",
    ),
    "viridis": (("#440154FF", "#482878FF", "#3E4A89FF", "#31688EFF", "#26828EFF", "#1F9E89FF", "#35B779FF", "#6DCD59FF", "#B4DE2CFF", "#FDE725FF"), "linear"),
    "inferno": (("#000004FF", "#1B0C42FF", "#4B0C6BFF", "#781C6DFF", "#A52C60FF", "#CF4446FF", "#ED6925FF", "#FB9A06FF", "#F7D03CFF", "#FCFFA4FF"), "linear"),
    "magma": (("#000004FF", "#180F3EFF", "#451077FF", "#721F81FF", "#9F2F7FFF", "#CD4071FF", "#F1605DFF", "#FD9567FF", "#FEC98DFF", "#FCFDBFFF"), "linear"),
    "plasma": (("#0D0887FF", "#47039FFF", "#7301A8FF", "#9C179EFF", "#BD3786FF", "#D8576BFF", "#ED7953FF", "#FA9E3BFF", "#FDC926FF", "#F0F921FF"), "linear"),
    "cividis": (("#00204DFF", "#00336FFF", "#39486BFF", "#575C6DFF", "#707173FF", "#8A8779FF", "#A69D75FF", "#C4B56CFF", "#E4CF5BFF", "#FFEA46FF"), "linear"),
    "jet": (("#00007F", "#0000FF", "#007FFF", "#00FFFF", "#7FFF7F", "#FFFF00", "#FF7F00", "#FF0000", "#7F0000"), "linear"),
    "turbo": (("#30123BFF", "#4662D7FF", "#36AAF9FF", "#1AE4B6FF", "#72FE5EFF", "#C7EF34FF", "#FABA39FF", "#F66B19FF", "#CB2A04FF", "#7A0403FF"), "linear"),
    "rocket": (("#03051AFF", "#2A1636FF", "#551E4FFF", "#841E5AFF", "#B41658FF", "#DD2C45FF", "#F06043FF", "#F5936AFF", "#F6C09EFF", "#FAEBDDFF"), "linear"),
    "mako": (("#0B0405FF", "#28192FFF", "#3B2F5EFF", "#40498EFF", "#366A9FFF", "#348AA6FF", "#38AAACFF", "#54C9ADFF", "#A0DFB9FF", "#DEF5E5FF"), "linear"),
    "gaf.seq": (("#092135", "#12436D", "#2073BC", "#6BACE6", "#ADD1F1"), "linear"),
    "bam": (("#65024B", "#9E3C85", "#C86FB1", "#E4AED6", "#F5E3EF", "#EFF3E5", "#C1DAA2", "#7BA755", "#457B2A", "#0D4C00"), "linear"),
    "berlin": (("#9EB0FF", "#5AA3DA", "#2D7597", "#1A4256", "#11181D", "#270D01", "#501803", "#8A3F2A", "#C37469", "#FFADAD"), "linear"),
    "broc": (("#2C1A4C", "#284477", "#4A759F", "#8BA7C2", "#CED9E5", "#E8E8D2", "#C5C58F", "#8C8C55", "#555527", "#262600"), "linear"),
    "cork": (("#2C194C", "#284578", "#48739E", "#83A1BE", "#CBD7E3", "#D2E1D2", "#8EB38D", "#4E884D", "#1C5B19", "#0F2903"), "linear"),
    "lisbon": (("#E6E5FF", "#9AAED2", "#5177A4", "#1E4368", "#111D2B", "#262419", "#575134", "#8D8556", "#C8C28F", "#FFFFD9"), "linear"),
    "managua": (("#FFCF67", "#DC9955", "#B96C46", "#92463B", "#662A3C", "#4E315D", "#4E5593", "#5B80BC", "#6DB0DD", "#81E7FF"), "linear"),
    "roma": (("#7E1700", "#995215", "#B07F2A", "#C8B455", "#D0E3A3", "#A4E5D2", "#5DC1D3", "#3191C1", "#2064AE", "#033198"), "linear"),
    "tofino": (("#DED9FF", "#92A3DD", "#4A6BAD", "#273C65", "#111825", "#112113", "#244D28", "#3F8144", "#87B86F", "#DBE69B"), "linear"),
    "vanimo": (("#FFCDFD", "#D280C3", "#A1498E", "#5C244F", "#22141C", "#1B1D11", "#36491A", "#5A7C2A", "#84B44C", "#BEFDA5"), "linear"),
    "vik": (("#001261", "#033E7D", "#1D6E9C", "#71A8C4", "#CADDE7", "#EACEBE", "#D39774", "#BD6432", "#8B2706", "#590008"), "linear"),
    "acton": (("#260D40", "#3E2E5E", "#534C7A", "#71618C", "#93658F", "#BC6992", "#D586AA", "#DFABC9", "#E8CDE4", "#F0EAFA"), "linear"),
    "bamako": (("#003B47", "#0E433F", "#1F4E34", "#365E26", "#527014", "#728302", "#988D03", "#BEA82E", "#E1C76D", "#FFE5AD"), "linear"),
    "bamO": (("#4F3043", "#874979", "#B776A6", "#D7B0C9", "#D6CBC6", "#BAC4A2", "#839165", "#606448", "#4C423B", "#4E3042"), "linear"),
    "batlow": (("#011959", "#103F60", "#1B5962", "#3C6D56", "#687B3D", "#9C892B", "#D29343", "#F8A17B", "#FDB6BB", "#FACCFA"), "linear"),
    "batlowK": (("#04050A", "#1A2C41", "#35525F", "#4F6657", "#6F7845", "#A08D38", "#D89E50", "#F6A986", "#FDB8BE", "#FACCFA"), "linear"),
    "batlowW": (("#011959", "#103F60", "#1A5862", "#396E59", "#647E42", "#999032", "#D0A35A", "#EEAF91", "#FED7D5", "#FFFEFE"), "linear"),
    "bilbao": (("#4C0001", "#732529", "#93454B", "#A06257", "#A6775C", "#AC8C60", "#B5A772", "#C2BCA3", "#D1D1CD", "#FFFFFF"), "linear"),
    "brocO": (("#372F38", "#384164", "#547199", "#8AA3BF", "#C1CCD0", "#CACBAB", "#9E9E6C", "#6A683C", "#443F29", "#372F37"), "linear"),
    "buda": (("#B301B3", "#B32B9E", "#B94792", "#C2618A", "#CA7982", "#D0917B", "#D7AA75", "#DDC36E", "#E5DE68", "#FFFF66"), "linear"),
    "corkO": (("#3F3E3A", "#3E445D", "#536D93", "#849EBA", "#ADC4C7", "#A1C4A6", "#73A36F", "#4E723A", "#434F2C", "#3F3E3A"), "linear"),
    "davos": (("#00054A", "#112C71", "#285190", "#43709D", "#5E8598", "#78968D", "#99AD88", "#C9D29E", "#F2F2D1", "#FEFEFE"), "linear"),
    "devon": (("#2C1A4C", "#293467", "#275085", "#3669AD", "#6181D0", "#979AE6", "#BAB3F1", "#D0CCF5", "#E7E4FA", "#FFFFFF"), "linear"),
    "glasgow": (("#361338", "#4F1A22", "#6A250B", "#744500", "#716311", "#687B47", "#60927D", "#74A9B0", "#A5BDD7", "#DBD3FF"), "linear"),
    "grayC": (("#000000", "#232323", "#3C3C3C", "#565656", "#6C6C6C", "#818181", "#9A9A9A", "#B6B6B6", "#D7D7D7", "#FFFFFF"), "linear"),
    "hawaii": (("#8C0273", "#922A58", "#964642", "#996330", "#9D831E", "#97A829", "#80C55F", "#65D89C", "#6BEADA", "#B3F2FD"), "linear"),
    "imola": (("#1A33B3", "#2446A9", "#2D599F", "#396B94", "#497B85", "#5F927B", "#7BAE74", "#98CB6D", "#C3E967", "#FFFF66"), "linear"),
    "lajolla": (("#191900", "#33220F", "#5A2F22", "#8F403D", "#C7504B", "#E0714F", "#E79452", "#EEB555", "#F8DE7B", "#FFFECB"), "linear"),
    "lapaz": (("#1A0C64", "#232D7B", "#2A4B8E", "#36679D", "#4C80A3", "#6D95A1", "#94A298", "#BFB199", "#EED2BF", "#FEF2F3"), "linear"),
    "lipari": (("#031326", "#13385A", "#46587A", "#6B5F76", "#8E616C", "#BB6461", "#E57B62", "#E7A279", "#E8C89E", "#FDF5DA"), "linear"),
    "navia": (("#031327", "#07345E", "#14578A", "#28728F", "#388285", "#4A937A", "#65AB6C", "#98CB6F", "#D7E5A7", "#FCF4D9"), "linear"),
    "naviaW": (("#041427", "#093660", "#1A5C89", "#2E778D", "#3F8884", "#559C79", "#7BBA71", "#BEDF95", "#EBF5D4", "#FEFEFD"), "linear"),
    "nuuk": (("#05598C", "#296283", "#497183", "#6F878D", "#929C96", "#ABAD96", "#BAB98D", "#C7C684", "#DFDF8D", "#FEFEB2"), "linear"),
    "oslo": (("#010101", "#0D1B29", "#133250", "#1F4C7B", "#3869A8", "#6489C6", "#89A0CA", "#AAB6CA", "#D3D5DA", "#FFFFFF"), "linear"),
    "romaO": (("#733957", "#874036", "#A2662C", "#C3A34B", "#D5D893", "#B4DEC5", "#74BBCD", "#4F87B8", "#5B538B", "#723959"), "linear"),
    "tokyo": (("#1C0E34", "#4B2044", "#683F4E", "#705751", "#726753", "#757A54", "#7C9859", "#8DC16E", "#C0ECAA", "#EFFCDD"), "linear"),
    "turku": (("#000000", "#242420", "#414135", "#5F5F44", "#7E7C52", "#A89864", "#CFA67C", "#EAAD98", "#FCC6C2", "#FFE6E6"), "linear"),
    "vikO": (("#4F1A3D", "#3A3567", "#3A6696", "#759EBC", "#BEC2C5", "#D9AE97", "#C57C56", "#943D24", "#681922", "#50193C"), "linear"),
}

_QUAL_PALS: dict[str, tuple[str, ...]] = {
    "cbPalette": ("#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#999999", "#000000"),
    "okabeito": ("#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#999999", "#000000"),
    "daqi": ("#9CFF9C", "#31FF00", "#31CF00", "#FFFF00", "#FFCF00", "#FF9A00", "#FF6464", "#FF0000", "#990000", "#CE30FF"),
    "daqi.bands": ("#009900", "#ff9900", "#ff0000", "#990099"),
    "gaf.cat": ("#12436D", "#28A197", "#801650", "#F46A25", "#3D3D3D", "#A285D1"),
    "gaf.focus": ("#BFBFBF", "#12436D"),
    "tol": ("#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377", "#BBBBBB"),
    "tol.bright": ("#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377", "#BBBBBB"),
    "tol.highcontrast": ("#004488", "#DDAA33", "#BB5566"),
    "tol.vibrant": ("#EE7733", "#0077BB", "#33BBEE", "#EE3377", "#CC3311", "#009988", "#BBBBBB"),
    "tol.muted": ("#CC6677", "#332288", "#DDCC77", "#117733", "#88CCEE", "#882255", "#44AA99", "#999933", "#AA4499", "#DDDDDD"),
    "tol.mediumcontrast": ("#EECC66", "#EE99AA", "#6699CC", "#997700", "#994455", "#004488"),
    "tol.pale": ("#BBCCEE", "#CCEEFF", "#CCDDAA", "#EEEEBB", "#FFCCCC", "#DDDDDD"),
    "tol.dark": ("#222255", "#225555", "#225522", "#666633", "#663333", "#555555"),
    "tol.light": ("#77AADD", "#EE8866", "#EEDD88", "#FFAABB", "#99DDFF", "#44BB99", "#BBCC33", "#AAAA00", "#DDDDDD"),
    "tableau": ("#5778a4", "#e49444", "#d1615d", "#85b6b2", "#6a9f58", "#e7ca60", "#a87c9f", "#f1a2a9", "#967662", "#b8b0ac"),
    "observable": ("#4269D0", "#EFB118", "#FF725C", "#6CC5B0", "#3CA951", "#FF8AB7", "#A463F2", "#97BBF5", "#9C6B4E", "#9498A0"),
    "wsp": ("#1594FD", "#F35B05", "#FFD10A", "#496C1A", "#B16F4F", "#162E76", "#C33900", "#FEA513", "#224807", "#4C2C00"),
    "wsp2": ("#1594FD", "#162E76", "#F35B05", "#C33900", "#FFD10A", "#FEA513", "#496C1A", "#224807", "#B16F4F", "#4C2C00"),
}

_HEX6_RE = re.compile(r"^#([0-9A-Fa-f]{6})$")
_HEX8_RE = re.compile(r"^#([0-9A-Fa-f]{8})$")
_HEX3_RE = re.compile(r"^#([0-9A-Fa-f]{3})$")
_HEX4_RE = re.compile(r"^#([0-9A-Fa-f]{4})$")


def _col2rgba(col: str) -> tuple[int, int, int, int] | None:
    """Convert an R colour string (named colour or hex) to 0-255 ``(r, g, b, a)``."""
    if not isinstance(col, str):
        return None
    s = col.strip()
    if m := _HEX6_RE.match(s):
        h = m.group(1)
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), 255)
    if m := _HEX8_RE.match(s):
        h = m.group(1)
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), int(h[6:8], 16))
    if m := _HEX3_RE.match(s):
        h = m.group(1)
        return (int(h[0] * 2, 16), int(h[1] * 2, 16), int(h[2] * 2, 16), 255)
    if m := _HEX4_RE.match(s):
        h = m.group(1)
        return (int(h[0] * 2, 16), int(h[1] * 2, 16), int(h[2] * 2, 16), int(h[3] * 2, 16))
    hex_val = _R_NAMED_COLORS.get(s.lower())
    if hex_val is not None:
        return (int(hex_val[1:3], 16), int(hex_val[3:5], 16), int(hex_val[5:7], 16), 255)
    return None


def _are_colors(x: Sequence[str]) -> list[bool]:
    return [_col2rgba(c) is not None for c in x]


def _r_rgb_mcv1(r: float, g: float, b: float, alpha: float | None = None) -> str:
    """Port of ``grDevices::rgb(..., maxColorValue = 1)`` (half-up rounding)."""
    ri = max(0, min(255, int(math.floor(255.0 * r + 0.5))))
    gi = max(0, min(255, int(math.floor(255.0 * g + 0.5))))
    bi = max(0, min(255, int(math.floor(255.0 * b + 0.5))))
    if alpha is None:
        return f"#{ri:02X}{gi:02X}{bi:02X}"
    ai = max(0, min(255, int(math.floor(255.0 * alpha + 0.5))))
    return f"#{ri:02X}{gi:02X}{bi:02X}{ai:02X}"


def _r_rgb_mcv255(r: float, g: float, b: float) -> str:
    """Port of ``grDevices::rgb(..., maxColorValue = 255)`` (truncation)."""
    ri = max(0, min(255, int(r)))
    gi = max(0, min(255, int(g)))
    bi = max(0, min(255, int(b)))
    return f"#{ri:02X}{gi:02X}{bi:02X}"


def _fmm_spline(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact port of R ``stats::splinefun(..., method = 'fmm')`` (Forsythe-Malcolm-Moler)."""
    n = len(x)
    b = np.zeros(n, dtype=np.float64)
    c = np.zeros(n, dtype=np.float64)
    d = np.zeros(n, dtype=np.float64)
    if n < 3:
        t = (y[1] - y[0]) / (x[1] - x[0])
        b[0] = b[1] = t
        return b, c, d

    d[0] = x[1] - x[0]
    c[1] = (y[1] - y[0]) / d[0]
    for i in range(1, n - 1):
        d[i] = x[i + 1] - x[i]
        b[i] = 2.0 * (d[i - 1] + d[i])
        c[i + 1] = (y[i + 1] - y[i]) / d[i]
        c[i] = c[i + 1] - c[i]

    b[0] = -d[0]
    b[n - 1] = -d[n - 2]
    c[0] = 0.0
    c[n - 1] = 0.0
    if n != 3:
        c[0] = c[2] / (x[3] - x[1]) - c[1] / (x[2] - x[0])
        c[n - 1] = c[n - 2] / (x[n - 1] - x[n - 3]) - c[n - 3] / (x[n - 2] - x[n - 4])
        c[0] = c[0] * d[0] * d[0] / (x[3] - x[0])
        c[n - 1] = -c[n - 1] * d[n - 2] * d[n - 2] / (x[n - 1] - x[n - 4])

    for i in range(1, n):
        t = float(d[i - 1] / b[i - 1])
        b[i] = _fma(-t, float(d[i - 1]), float(b[i]))
        c[i] = _fma(-t, float(c[i - 1]), float(c[i]))

    c[n - 1] = c[n - 1] / b[n - 1]
    for i in range(n - 2, -1, -1):
        c[i] = _fma(-float(d[i]), float(c[i + 1]), float(c[i])) / float(b[i])

    b[n - 1] = _fma(float(d[n - 2]), _fma(2.0, float(c[n - 1]), float(c[n - 2])), float(y[n - 1] - y[n - 2]) / float(d[n - 2]))
    for i in range(n - 1):
        b[i] = _fma(-float(d[i]), _fma(2.0, float(c[i]), float(c[i + 1])), float(y[i + 1] - y[i]) / float(d[i]))
        d[i] = (c[i + 1] - c[i]) / d[i]
        c[i] = 3.0 * c[i]
    c[n - 1] = 3.0 * c[n - 1]
    d[n - 1] = d[n - 2]
    return b, c, d


def _eval_fmm(x: np.ndarray, y: np.ndarray, xout: np.ndarray) -> np.ndarray:
    b, c, d = _fmm_spline(x, y)
    idx = np.clip(np.searchsorted(x, xout, side="right") - 1, 0, len(x) - 2)
    out = np.empty(len(xout), dtype=np.float64)
    for k in range(len(xout)):
        i = int(idx[k])
        dx = float(xout[k] - x[i])
        out[k] = _fma(dx, _fma(dx, _fma(dx, float(d[i]), float(c[i])), float(b[i])), float(y[i]))
    return out


def _approx_linear(x: np.ndarray, y: np.ndarray, xout: np.ndarray) -> np.ndarray:
    """Exact port of R ``stats::approxfun(x, y)(xout)`` linear interpolation."""
    idx = np.clip(np.searchsorted(x, xout, side="right") - 1, 0, len(x) - 2)
    out = np.empty(len(xout), dtype=np.float64)
    for k in range(len(xout)):
        xv = float(xout[k])
        i = int(idx[k])
        if xv == x[i]:
            out[k] = y[i]
        elif xv >= x[-1]:
            out[k] = y[-1]
        else:
            t = (xv - float(x[i])) / (float(x[i + 1]) - float(x[i]))
            out[k] = _fma(float(y[i + 1]) - float(y[i]), t, float(y[i]))
    return out


def _color_ramp_palette(colors: Sequence[str], n: int, interpolate: str = "linear") -> list[str]:
    """Exact port of ``grDevices::colorRampPalette(colors, interpolate = interpolate)(n)``."""
    if n <= 0:
        return []
    rgbas = [_col2rgba(c) for c in colors]
    if any(v is None for v in rgbas):
        raise ValueError("Invalid colour in palette.")
    arr = np.array([[r / 255.0, g / 255.0, b / 255.0] for r, g, b, _ in rgbas], dtype=np.float64)
    if arr.shape[0] == 1:
        arr = np.vstack([arr, arr])
    x = np.linspace(0.0, 1.0, arr.shape[0])
    xq = np.linspace(0.0, 1.0, n)

    chans = []
    for col_idx in range(3):
        y = arr[:, col_idx]
        if interpolate == "spline":
            vals = _eval_fmm(x, y, xq)
        else:
            vals = _approx_linear(x, y, xq)
        vals = np.clip(vals, 0.0, 1.0) * 255.0
        chans.append(vals)

    return [_r_rgb_mcv255(chans[0][i], chans[1][i], chans[2][i]) for i in range(n)]


def _hcl_to_hex(h: float, c: float = 100.0, l: float = 65.0) -> str:
    """Exact port of ``grDevices::hcl(h, c, l, fixup = TRUE)``."""
    rad = math.radians(h)
    u = c * math.cos(rad)
    v = c * math.sin(rad)
    Xn, Yn, Zn = 0.95047, 1.0, 1.08883
    u_n = 4.0 * Xn / (Xn + 15.0 * Yn + 3.0 * Zn)
    v_n = 9.0 * Yn / (Xn + 15.0 * Yn + 3.0 * Zn)
    if l <= 0.0:
        return "#000000"
    Y = Yn * (l * (3.0 / 29.0) ** 3 if l <= 8.0 else ((l + 16.0) / 116.0) ** 3)
    a = (52.0 * l / (u + 13.0 * l * u_n) - 1.0) / 3.0
    b = -5.0 * Y
    cc = -1.0 / 3.0
    d = Y * (39.0 * l / (v + 13.0 * l * v_n) - 5.0)
    X = (d - b) / (a - cc)
    Z = X * a + b

    r = 3.240479 * X - 1.537150 * Y - 0.498535 * Z
    g = -0.969256 * X + 1.875992 * Y + 0.041556 * Z
    b_ = 0.055648 * X - 0.204043 * Y + 1.057311 * Z

    def gamma_srgb(val: float) -> float:
        val = max(0.0, min(1.0, val))
        return 12.92 * val if val <= 0.00304 else 1.055 * (val ** (1.0 / 2.4)) - 0.055

    return _r_rgb_mcv1(gamma_srgb(r), gamma_srgb(g), gamma_srgb(b_))


def _adjust_lightness(cols: list[str], lightness: float = 0.5) -> list[str]:
    if lightness == 0.5:
        return cols
    factor = (lightness - 0.5) * 2.0
    out: list[str] = []
    for col in cols:
        rgba = _col2rgba(col)
        assert rgba is not None
        r, g, b, a = [v / 255.0 for v in rgba]
        if factor > 0:
            r, g, b = r + (1.0 - r) * factor, g + (1.0 - g) * factor, b + (1.0 - b) * factor
        elif factor < 0:
            r, g, b = r * (1.0 + factor), g * (1.0 + factor), b * (1.0 + factor)
        out.append(_r_rgb_mcv1(r, g, b, alpha=a))
    return out


def _adjust_saturation(cols: list[str], saturation: float = 0.5) -> list[str]:
    if saturation == 0.5:
        return cols
    factor = (saturation - 0.5) * 2.0
    out: list[str] = []
    for col in cols:
        rgba = _col2rgba(col)
        assert rgba is not None
        r, g, b, a = [v / 255.0 for v in rgba]
        lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
        nr = max(0.0, min(1.0, r + (r - lum) * factor))
        ng = max(0.0, min(1.0, g + (g - lum) * factor))
        nb = max(0.0, min(1.0, b + (b - lum) * factor))
        out.append(_r_rgb_mcv1(nr, ng, nb, alpha=a))
    return out


def _finalise(
    cols: Sequence[str],
    direction: int,
    alpha: float,
    lightness: float,
    saturation: float,
) -> list[str]:
    out = list(cols)
    if direction == -1:
        out = out[::-1]
    alpha_hex = f"{int(round(alpha * 255)):02X}"
    out = [f"{c[:7]}{alpha_hex}" for c in out]
    out = _adjust_lightness(out, lightness)
    out = _adjust_saturation(out, saturation)
    return out


def _slice_begin_end(cols: Sequence[str], begin: float, end: float) -> list[str]:
    m = len(cols)
    i1 = int(round((m - 1) * begin))
    i2 = int(round((m - 1) * end))
    if i1 <= i2:
        return list(cols[i1 : i2 + 1])
    return list(cols[i2 : i1 + 1])[::-1]


def _brewer_pal(n: int, name: str, begin: float = 0.0, end: float = 1.0) -> list[str]:
    n_clamped = min(max(n, 3), _MAXCOLORS[name])
    cols = list(_BREWER_PALS[name][n_clamped])
    if name in _BREWER_SEQ_SCHEMES and (begin != 0.0 or end != 1.0):
        cols = _slice_begin_end(cols, begin, end)
        cols = _color_ramp_palette(cols, n_clamped, interpolate="linear")
    return cols


def _brewer_palette(
    n: int,
    scheme: str,
    direction: int,
    begin: float,
    end: float,
    alpha: float,
    lightness: float,
    saturation: float,
) -> list[str]:
    max_n = _MAXCOLORS[scheme]
    if n < 3 and scheme in _BREWER_QUAL_SCHEMES:
        cols = _brewer_pal(3, scheme)[:n]
    elif 3 <= n <= max_n:
        cols = _brewer_pal(n, scheme, begin=begin, end=end)
    else:
        base_cols = _brewer_pal(max_n, scheme, begin=begin, end=end)
        if direction == -1:
            base_cols = base_cols[::-1]
            direction = 1
        cols = _color_ramp_palette(base_cols, n, interpolate="spline")
    return _finalise(cols, direction, alpha, lightness, saturation)


def _hue_palette(
    n: int,
    direction: int,
    begin: float,
    end: float,
    alpha: float,
    lightness: float,
    saturation: float,
) -> list[str]:
    h1, h2 = 15.0, 375.0
    if ((h2 - h1) % 360.0) < 1.0 and n > 0:
        h2 = h2 - 360.0 / n
    hs = h1 + (h2 - h1) * begin
    he = h1 + (h2 - h1) * end
    hues = np.linspace(hs, he, n)
    cols = [_hcl_to_hex(float(h), c=100.0, l=65.0) for h in hues]
    return _finalise(cols, direction, alpha, lightness, saturation)


def _grey_palette(
    n: int,
    direction: int,
    begin: float,
    end: float,
    alpha: float,
    lightness: float,
    saturation: float,
) -> list[str]:
    if begin == 0:
        begin = 0.1
    if end == 1:
        end = 0.9
    if n == 1:
        begin = 0.5
        end = 0.5
    levels = np.linspace(end, begin, n)
    cols = [_r_rgb_mcv1(float(lv), float(lv), float(lv)) for lv in levels]
    return _finalise(cols, direction, alpha, lightness, saturation)


def _seq_palette(
    n: int,
    scheme: str,
    direction: int,
    begin: float,
    end: float,
    alpha: float,
    lightness: float,
    saturation: float,
) -> list[str]:
    base, interp = _SEQ_DIV_STOPS[scheme]
    cols = [c[:7] for c in base]
    cols = _slice_begin_end(cols, begin, end)
    cols = _color_ramp_palette(cols, n, interpolate=interp)
    return _finalise(cols, direction, alpha, lightness, saturation)


def _qual_palette(
    n: int,
    scheme: str,
    direction: int,
    alpha: float,
    lightness: float,
    saturation: float,
) -> list[str]:
    cols = list(_QUAL_PALS[scheme])
    max_n = len(cols)
    if n < 1 or n > max_n:
        raise ValueError(f"Too many colours selected for `{scheme}`. `n` should be between 1 and {max_n}.")
    if direction == -1:
        cols = cols[::-1]
    return _finalise(cols[:n], 1, alpha, lightness, saturation)


def openColours(
    scheme: str | Sequence[str] = "default",
    n: int | None = None,
    alpha: float = 1.0,
    begin: float = 0.0,
    end: float = 1.0,
    direction: int = 1,
    saturation: float = 0.5,
    lightness: float = 0.5,
) -> list[str]:
    """Generate a list of hex colour codes (``#RRGGBBAA``) matching R ``openair::openColours``."""
    def fix_01(x: float) -> float:
        return max(0.0, min(1.0, float(x)))

    alpha = fix_01(alpha)
    begin = fix_01(begin)
    end = fix_01(end)
    lightness = fix_01(lightness)
    saturation = fix_01(saturation)
    direction = -1 if direction < 0 else 1

    scheme_list = [scheme] if isinstance(scheme, str) else list(scheme)

    # User-supplied colour vectors
    if len(scheme_list) > 1 or scheme_list[0] not in (_ALL_SCHEMES | {"wsp", "wsp2"}):
        if len(scheme_list) > 1 and any(s in _ALL_SCHEMES for s in scheme_list):
            raise ValueError(
                "Please provide either 1 `openColours` palette or a sequence of valid R colours."
            )
        check = _are_colors(scheme_list)
        if not all(check):
            bad = [s for s, ok in zip(scheme_list, check) if not ok]
            raise ValueError(
                f"The following are neither valid R colours nor `openColours` palettes: {bad}"
            )
        # Convert R colour names/hex to #RRGGBB before interpolating
        hex_cols = []
        for s in scheme_list:
            rgba = _col2rgba(s)
            assert rgba is not None
            hex_cols.append(f"#{rgba[0]:02X}{rgba[1]:02X}{rgba[2]:02X}")
        cols = _slice_begin_end(hex_cols, begin, end)
        cols = _color_ramp_palette(cols, 100 if n is None else int(n), interpolate="linear")
        return _finalise(cols, direction, alpha, lightness, saturation)

    name = scheme_list[0]
    n_out = int(n) if n is not None else (_QUAL_SCHEMES[name] if name in _QUAL_SCHEMES else 100)

    if name == "brewer1":
        name = "Set1"

    if name in _BREWER_SCHEMES:
        return _brewer_palette(n_out, name, direction, begin, end, alpha, lightness, saturation)
    if name == "hue":
        return _hue_palette(n_out, direction, begin, end, alpha, lightness, saturation)
    if name == "greyscale":
        return _grey_palette(n_out, direction, begin, end, alpha, lightness, saturation)
    if name in _SEQ_DIV_STOPS:
        return _seq_palette(n_out, name, direction, begin, end, alpha, lightness, saturation)
    return _qual_palette(n_out, name, direction, alpha, lightness, saturation)


openColors = openColours


def openSchemes(
    palette_type: str | Sequence[str] = ("seq", "div", "qual"),
    n: int | None = None,
) -> pd.DataFrame:
    """List available colour schemes in ``openair`` as a DataFrame."""
    types = [palette_type] if isinstance(palette_type, str) else list(palette_type)
    valid = {"seq", "div", "qual"}
    bad = [t for t in types if t not in valid]
    if bad or not types:
        raise ValueError(f"`palette_type` must be a subset of {sorted(valid)}, got {types!r}.")

    parts: list[pd.DataFrame] = []
    if "seq" in types:
        seq_pals = list(dict.fromkeys([*_SEQ_SCHEMES, *_BREWER_SEQ_SCHEMES]))
        parts.append(pd.DataFrame({"palette": seq_pals, "type": "sequential", "max_n": np.nan}))
    if "div" in types:
        div_pals = list(dict.fromkeys([*_DIV_SCHEMES, *_BREWER_DIV_SCHEMES]))
        parts.append(pd.DataFrame({"palette": div_pals, "type": "diverging", "max_n": np.nan}))
    if "qual" in types:
        qual_pals = list(dict.fromkeys([*_QUAL_SCHEMES.keys(), *_BREWER_QUAL_SCHEMES]))
        max_ns = [float(_QUAL_SCHEMES[p]) if p in _QUAL_SCHEMES else float(_QUALNUM[p]) for p in qual_pals]
        parts.append(pd.DataFrame({"palette": qual_pals, "type": "qualitative", "max_n": max_ns}))

    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["palette", "type", "max_n"])
    out["max_n"] = out["max_n"].astype("float64")
    if n is not None:
        out = out[out["max_n"].isna() | (out["max_n"] >= n)].reset_index(drop=True)
    return out


__all__ = ["openColours", "openColors", "openSchemes", "_col2rgba", "_are_colors"]
