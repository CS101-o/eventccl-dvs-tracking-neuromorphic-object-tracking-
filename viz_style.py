"""
Shared colours, line styles and names for every figure (visuals/, per-sequence
benchmark plots). One hue per tracker family (validated categorical slots:
light steps for print, dark steps for the black video background); variants are
told apart by line style. Green is reserved for ground truth.
"""

TRACKERS = ["A_CCL", "A2_Attn", "B_MVP6", "C_SNN_Fixed", "D_SNN_Scale", "E_SNN_Kalman",
            "F_Pure_Pool", "F2_SNN_Pool", "G_ShapeAware"]
BASELINES = ["Stay_at_start", "Frame_centre"]
SERIES = TRACKERS + BASELINES
SHORT = {"A_CCL": "A", "A2_Attn": "A2", "B_MVP6": "B", "C_SNN_Fixed": "C", "D_SNN_Scale": "D",
         "E_SNN_Kalman": "E", "F_Pure_Pool": "F", "F2_SNN_Pool": "F2", "G_ShapeAware": "G",
         "Stay_at_start": "stay", "Frame_centre": "centre"}

# One hue per tracker family (validated categorical slots; light for print, dark
# steps for the black video background), variants told apart by line style.
LIGHT = {"A": "#257de0", "B": "#f47230", "SNN": "#6a4ce2", "F": "#f2a600", "G": "#ec4647",
         "base": "#666666", "GT": "#008a17"}
DARK = {"A": "#338ced", "B": "#e76624", "SNN": "#9887ef", "F": "#d28e05", "G": "#eb6263",
        "base": "#9c9c9c", "GT": "#0aac23"}
STYLE = {  # family, matplotlib linestyle, line width
    "A_CCL": ("A", "-", 1.6), "A2_Attn": ("A", "--", 1.6), "B_MVP6": ("B", "-", 1.6),
    "C_SNN_Fixed": ("SNN", "-", 1.6), "D_SNN_Scale": ("SNN", "--", 1.6), "E_SNN_Kalman": ("SNN", ":", 1.8),
    "F_Pure_Pool": ("F", "-", 1.6), "F2_SNN_Pool": ("F", "--", 1.6), "G_ShapeAware": ("G", "-", 2.6),
    "Stay_at_start": ("base", "-", 1.6), "Frame_centre": ("base", "--", 1.6),
}


def colour(name, dark=False):
    return (DARK if dark else LIGHT)[STYLE[name][0]]


def bgr(hex_):
    h = hex_.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


def label(name):
    return f"{SHORT[name]} ({name})" if name in TRACKERS else name.replace("_", " ")
