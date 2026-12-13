# presentation labels and colors shared by the article figures.

from textwrap import fill


GROUP_LABELS = {"BASE": "Reference Dataset", "Km": "Road Location", "RS": "Remote Sensing"}
REFERENCE = GROUP_LABELS["BASE"]
LOCATION = GROUP_LABELS["Km"]
REMOTE = GROUP_LABELS["RS"]
OFFSET_LABELS = {500: "500 m", 1000: "1,000 m"}

FEATURE_SET_LABELS = {
    "BASE": REFERENCE,
    "BASE_KM": f"{REFERENCE} and {LOCATION}",
    "BASE_RS500": f"{REFERENCE} and {REMOTE} ({OFFSET_LABELS[500]})",
    "BASE_RS1000": f"{REFERENCE} and {REMOTE} ({OFFSET_LABELS[1000]})",
    "BASE_KM_RS500": f"{REFERENCE}, {LOCATION} and {REMOTE} ({OFFSET_LABELS[500]})",
    "BASE_KM_RS1000": f"{REFERENCE}, {LOCATION} and {REMOTE} ({OFFSET_LABELS[1000]})",
}
MODEL_LABELS = {"rf": "RF", "xgb": "XGBoost", "mlp": "MLP"}
MODEL_COLORS = {"rf": "#0072B2", "xgb": "#D55E00", "mlp": "#CC79A7"}
CLASS_COLORS = {"LI": "#4C78A8", "HI": "#E45756"}
METRIC_LABELS = {"test_auc_roc": "AUC-ROC", "test_f1_macro": "F1-macro"}
HI_PROPORTION = "HI proportion"
HI_SCORE = "cross-fitted HI score"

FEATURE_LABELS = {
    "P": "P", "Pcum_3m": "P3", "Pcum_6m": "P6", "T": "T",
    "PET": "PET", "PETcum_3m": "PET3", "PETcum_6m": "PET6",
    "WaterLevel": "WL", "WaterLev_disp_3month": "WL3", "WaterLev_disp_6month": "WL6",
    "Month_Sin": "MonthSin", "Month_Cos": "MonthCos",
    "Autumn": "Autumn", "Spring": "Spring", "Summer": "Summer", "Winter": "Winter",
    "TFlow_growingMedium": "TGM", "TFlow_growingLow": "TGL",
    "TFlow_decreasingHigh": "TDH", "TFlow_decreasingMedium": "TDM", "TFlow_decreasingLow": "TDL",
    "Km": "Km",
    **{f"{index}_{stat}_{suffix}": f"{index}{label}"
       for index in ("NDVI", "NDMI", "MNDWI", "LST")
       for stat, label in (("mean", "Mean"), ("std", "SD"))
       for suffix in ("500m", "1km")},
}

FIGURE_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.titleweight": "bold",
    "savefig.facecolor": "white",
}


def wrapped_configuration(feature_set: str, width: int = 16) -> str:
    """Wrap labels while keeping a distance and its unit on the same line."""
    label = FEATURE_SET_LABELS[feature_set].replace(" m)", "\u00a0m)")
    return fill(label, width=width, break_long_words=False, break_on_hyphens=False)
