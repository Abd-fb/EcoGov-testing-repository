import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import pycountry
from pathlib import Path

# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="EcoGov | Economic Policy Simulator",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"

# EcoGov palette
GREEN, LIGHT_GREEN = "#75AD83", "#E5F3E8"
BLUE, LIGHT_BLUE = "#6CA6D9", "#E5F0FA"
ORANGE, LIGHT_ORANGE = "#E9A15B", "#FFF0DF"
YELLOW, LIGHT_YELLOW = "#E5C85B", "#FFF8D9"
RED, LIGHT_RED = "#D97979", "#FBE8E7"

# Three additional colours
LIGHT_GREY, GOLD, LIGHT_EMERALD = "#EEF1F3", "#D6AD3B", "#DDF4E8"
EMERALD = "#42A879"

BLACK, DARK, MUTED = "#20252B", "#303B46", "#73808D"
WHITE, BG, BORDER = "#FFFFFF", "#F7F9FA", "#E2E8ED"

STAGFLATION_THRESHOLD = 0.47
SLOWDOWN_THRESHOLD = 0.30

COUNTRY_ALIASES = {
    "Egypt, Arab Rep.": "EG", "Iran, Islamic Rep.": "IR",
    "Kyrgyz Republic": "KG", "Lao PDR": "LA",
    "Russian Federation": "RU", "Slovak Republic": "SK",
    "Syrian Arab Republic": "SY", "Turkiye": "TR", "Turkey": "TR",
    "Venezuela, RB": "VE", "West Bank and Gaza": "PS",
    "Yemen, Rep.": "YE", "Congo, Dem. Rep.": "CD",
    "Congo, Rep.": "CG", "Korea, Rep.": "KR",
    "Korea, Dem. People's Rep.": "KP", "Micronesia, Fed. Sts.": "FM",
    "Gambia, The": "GM", "Bahamas, The": "BS",
    "Cote d'Ivoire": "CI", "Côte d'Ivoire": "CI",
    "Hong Kong SAR, China": "HK", "Macao SAR, China": "MO",
    "Brunei Darussalam": "BN", "Timor-Leste": "TL", "Czechia": "CZ",
}

COUNTRY_THEMES = {
    "AL": ("#D62828", "#202020"), "PK": ("#087A45", "#FFFFFF"),
    "BD": ("#087A45", "#D62828"), "IN": ("#E88A32", "#16834B"),
    "TR": ("#D62828", "#FFFFFF"), "CN": ("#D62828", "#E5C85B"),
    "JP": ("#D62828", "#FFFFFF"), "KR": ("#D62828", "#202020"),
    "UA": ("#3986D5", "#E5C85B"), "RU": ("#3976B8", "#D94C4C"),
    "BR": ("#16834B", "#E5C85B"), "ZA": ("#16834B", "#D94C4C"),
    "NG": ("#16834B", "#FFFFFF"), "EG": ("#D62828", "#202020"),
    "ID": ("#D62828", "#FFFFFF"), "MY": ("#3976B8", "#D62828"),
    "TH": ("#C94D55", "#3976B8"), "VN": ("#D62828", "#E5C85B"),
    "PH": ("#3976B8", "#D62828"), "KE": ("#202020", "#16834B"),
    "GH": ("#D62828", "#16834B"), "ET": ("#16834B", "#E5C85B"),
    "SA": ("#087A45", "#FFFFFF"), "IR": ("#16834B", "#D62828"),
    "MX": ("#16834B", "#D62828"), "AR": ("#3986D5", "#E5C85B"),
    "CO": ("#E5C85B", "#3976B8"), "PE": ("#D62828", "#FFFFFF"),
    "CL": ("#3976B8", "#D62828"), "LK": ("#D69B35", "#16834B"),
    "NP": ("#D62828", "#3976B8"), "MM": ("#E5C85B", "#16834B"),
    "KH": ("#3976B8", "#D62828"), "LA": ("#D62828", "#3976B8"),
    "UZ": ("#3986D5", "#16834B"), "KZ": ("#3986D5", "#E5C85B"),
    "AZ": ("#3986D5", "#16834B"), "GE": ("#D62828", "#FFFFFF"),
    "AM": ("#D97945", "#3976B8"), "JO": ("#16834B", "#D62828"),
    "MA": ("#D62828", "#E5C85B"), "TN": ("#D62828", "#FFFFFF"),
    "DZ": ("#16834B", "#D62828"), "SN": ("#16834B", "#E5C85B"),
    "CI": ("#E88A32", "#16834B"), "CM": ("#16834B", "#D62828"),
    "UG": ("#202020", "#E5C85B"), "TZ": ("#16834B", "#3986D5"),
    "ZM": ("#16834B", "#D97945"), "ZW": ("#16834B", "#E5C85B"),
    "RW": ("#3986D5", "#E5C85B"), "CD": ("#3986D5", "#D97945"),
    "CG": ("#16834B", "#D97945"), "BO": ("#D62828", "#E5C85B"),
    "EC": ("#E5C85B", "#3976B8"), "PY": ("#D62828", "#3976B8"),
    "VE": ("#E5C85B", "#3976B8"), "DO": ("#D62828", "#3976B8"),
    "HN": ("#3986D5", "#FFFFFF"), "GT": ("#3986D5", "#FFFFFF"),
    "SV": ("#3986D5", "#FFFFFF"), "NI": ("#3986D5", "#FFFFFF"),
    "CR": ("#3976B8", "#D62828"), "PA": ("#D62828", "#3976B8"),
}

DEFAULT_THEME = {"primary": GREEN, "secondary": BLUE, "light": LIGHT_GREEN}


def get_country_code(country):
    if country in COUNTRY_ALIASES:
        return COUNTRY_ALIASES[country]
    try:
        return pycountry.countries.search_fuzzy(country)[0].alpha_2
    except LookupError:
        return None


def get_country_theme(code):
    if code in COUNTRY_THEMES:
        primary, secondary = COUNTRY_THEMES[code]
        return {"primary": primary, "secondary": secondary, "light": LIGHT_BLUE}
    return DEFAULT_THEME


# ============================================================
# 2. LOAD DATA AND MODELS
# ============================================================

@st.cache_data
def load_data():
    features = pd.read_csv(DATA / "economic_data_features.csv")
    training = pd.read_csv(DATA / "train_data.csv")
    return features, training


@st.cache_resource
def load_models():
    return {
        "gdp": joblib.load(MODELS / "gdp_growth_xgboost.pkl"),
        "stagflation": joblib.load(MODELS / "final_stagflation_logistic.pkl"),
        "slowdown": joblib.load(MODELS / "final_growth_slowdown_logistic.pkl"),
    }


try:
    features, training = load_data()
    models = load_models()
except Exception as error:
    st.error(f"Could not load project data or models: {error}")
    st.stop()


# ============================================================
# 3. FEATURE PREPARATION
# ============================================================

original_features = [
    "Inflation", "GDP_growth", "Unemployment",
    "Inflation_lag1", "Inflation_lag2",
    "GDP_growth_lag1", "GDP_growth_lag2",
    "Unemployment_lag1", "Unemployment_lag2",
    "Historical_inflation_avg", "Potential_growth",
]

expanded_features = original_features + [
    "Inflation_volatility", "Inflation_acceleration",
    "GDP_growth_avg_3yr", "GDP_growth_volatility",
    "GDP_growth_change", "Unemployment_change",
    "Unemployment_avg_3yr",
]

country_features = [
    c for c in training.columns if c.startswith("Country_")
]


def get_model_features(model, fallback, model_name):
    names = getattr(model, "feature_names_in_", None)

    if names is None and hasattr(model, "get_booster"):
        try:
            names = model.get_booster().feature_names
        except Exception:
            names = None

    names = list(names) if names is not None else list(fallback)

    if not names:
        raise ValueError(
            f"Could not identify expected features for {model_name}."
        )

    return names


def create_model_inputs(country):

    country_data = features[
        features["Country"] == country
    ].sort_values("Year")

    if country_data.empty:
        raise ValueError("No feature data found for this country.")

    current_row = country_data.iloc[-1]

    country_template = training[
        training["Country"] == country
    ]

    if country_template.empty:
        raise ValueError("Country not found in training data.")

    template = country_template.iloc[0]

    candidate_values = {}

    for column in expanded_features:

        if column not in current_row.index:
            raise ValueError(f"Missing feature in dataset: {column}")

        candidate_values[column] = current_row[column]

    for column in country_features:

        if column not in template.index:
            raise ValueError(f"Missing country dummy: {column}")

        candidate_values[column] = template[column]

    candidate = pd.DataFrame([candidate_values])

    original_model_features = original_features + country_features
    expanded_model_features = expanded_features + country_features

    feature_sets = {
        "gdp": get_model_features(
            models["gdp"],
            original_model_features,
            "GDP forecasting model",
        ),
        "stagflation": get_model_features(
            models["stagflation"],
            expanded_model_features,
            "Stagflation classifier",
        ),
        "slowdown": get_model_features(
            models["slowdown"],
            original_model_features,
            "Growth slowdown classifier",
        ),
    }

    prepared = {}

    for key, required in feature_sets.items():

        missing = [
            c for c in required
            if c not in candidate.columns
        ]

        if missing:
            raise ValueError(
                f"{key} model requires unavailable features: "
                f"{', '.join(missing)}"
            )

        prepared[key] = candidate[required].copy().astype(float)

    return (
        prepared["gdp"],
        prepared["stagflation"],
        prepared["slowdown"],
        current_row,
        country_data,
    )


# ============================================================
# 4. STYLING
# ============================================================

st.markdown(
    f"""
    <style>
    :root {{
      --green:{GREEN}; --light-green:{LIGHT_GREEN}; --blue:{BLUE};
      --light-blue:{LIGHT_BLUE}; --orange:{ORANGE}; --light-orange:{LIGHT_ORANGE};
      --yellow:{YELLOW}; --light-yellow:{LIGHT_YELLOW}; --red:{RED};
      --light-red:{LIGHT_RED}; --light-grey:{LIGHT_GREY}; --gold:{GOLD};
      --light-emerald:{LIGHT_EMERALD}; --emerald:{EMERALD};
      --black:{BLACK}; --muted:{MUTED};
    }}
    .stApp {{background:linear-gradient(135deg,#F8FBF9 0%,#F5F8FC 52%,#FFF9F2 100%); color:{BLACK};}}
    /* Subtle custom cursor plus animated hover response. */
    html, body, .stApp {{cursor: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='32' height='32' viewBox='0 0 32 32'%3E%3Ccircle cx='12' cy='12' r='7' fill='%2375AD83' fill-opacity='.22' stroke='%233E8660' stroke-width='1.7'/%3E%3Ccircle cx='12' cy='12' r='2' fill='%233E8660'/%3E%3C/svg%3E") 12 12, auto;}}
    a, button, [role="button"], input, select, textarea, [data-baseweb="select"] {{cursor:pointer;}}
    button, a, [role="button"] {{transition:transform .18s ease, box-shadow .22s ease, border-color .22s ease;}}
    button:hover, a:hover, [role="button"]:hover {{transform:translateY(-2px); box-shadow:0 7px 18px rgba(80,135,115,.16);}}
    @media (prefers-reduced-motion: reduce) {{*,*::before,*::after {{transition:none!important; animation:none!important;}}}}
    [data-testid="stSidebar"] {{
      background:linear-gradient(180deg,{LIGHT_GREEN} 0%,{LIGHT_BLUE} 100%);
      border-right:1px solid #DCE6E7;
    }}
    h1,h2,h3,h4 {{color:{BLACK}; letter-spacing:-.35px;}}
    p,label {{color:#465563;}}
    [data-testid="stMetric"] {{
      background:white; border:1px solid {BORDER}; padding:15px;
      border-radius:15px; box-shadow:0 3px 12px rgba(32,37,43,.035);
    }}
    [data-testid="stMetricLabel"] {{color:{MUTED}; font-weight:600;}}
    [data-testid="stMetricValue"] {{color:{BLACK}; font-weight:750;}}
    .hero {{
      position:relative; overflow:hidden;
      background:linear-gradient(118deg,#DFF0E4 0%,#E2EFFB 48%,#FFF0DF 100%);
      padding:34px 36px; border-radius:23px; border:1px solid #D5E5E1;
      margin-bottom:18px; box-shadow:0 10px 28px rgba(63,103,91,.08);
    }}
    .hero:after {{content:"";position:absolute;width:250px;height:250px;border-radius:50%;
      right:-65px;top:-115px;background:radial-gradient(circle,rgba(255,255,255,.72),rgba(255,255,255,0));}}
    .hero-kicker {{font-size:11px;letter-spacing:2.4px;font-weight:800;color:#4E8066;text-transform:uppercase;}}
    .hero h1 {{font-size:43px; font-weight:900; letter-spacing:-1.7px; margin:7px 0 3px 0;}}
    .hero .tagline {{font-size:18px;font-weight:750;color:#344C5B;margin:3px 0 9px 0;}}
    .hero p {{color:#526575; margin:3px 0;max-width:850px;}}
    .coverage-wrap {{margin:14px 0 22px 0;}}
    .coverage-heading {{font-size:19px;font-weight:850;color:{BLACK};margin:0 0 4px 0;}}
    .coverage-sub {{font-size:12px;color:{MUTED};margin-bottom:12px;}}
    .coverage-card {{background:rgba(255,255,255,.92);border:1px solid {BORDER};
      border-radius:17px;padding:18px 19px;min-height:118px;box-shadow:0 5px 18px rgba(39,68,75,.045);}}
    .coverage-label {{font-size:11px;font-weight:800;letter-spacing:.8px;color:{MUTED};text-transform:uppercase;}}
    .coverage-value {{font-size:29px;font-weight:900;letter-spacing:-.8px;color:{BLACK};margin:6px 0 2px 0;}}
    .coverage-note {{font-size:11px;color:#758391;line-height:1.4;}}
    .coverage-strip {{height:4px;border-radius:5px;margin-top:11px;}}
    .country-panel {{
      background:linear-gradient(115deg,#E5F3E8 0%,#E5F0FA 65%,white 100%);
      border:1px solid #DCE6E7; border-left:6px solid {GREEN};
      border-radius:17px; padding:19px 22px; margin:8px 0 20px 0;
    }}
    .country-name {{font-size:27px; font-weight:850; color:{BLACK}; margin:0;}}
    .country-sub {{font-size:13px; color:{MUTED}; margin-top:5px;}}
    .tag {{
      display:inline-block; background:rgba(255,255,255,.82); border:1px solid #DDE5E9;
      color:#465563; border-radius:18px; padding:5px 10px; margin:8px 5px 0 0;
      font-size:12px; font-weight:650;
    }}
    .forecast-card {{
      background:white; border:1px solid {BORDER}; border-radius:16px;
      padding:18px; min-height:165px; box-shadow:0 3px 12px rgba(32,37,43,.035);
    }}
    .forecast-label {{font-size:12px; color:{MUTED}; font-weight:700; letter-spacing:.5px;}}
    .forecast-value {{font-size:30px; color:{BLACK}; font-weight:850; margin:8px 0 4px 0;}}
    .forecast-note {{font-size:11px; color:#81909C; line-height:1.5;}}
    .accent {{height:4px; border-radius:5px; margin-top:13px;}}
    .section-note {{color:{MUTED}; font-size:13px; margin-top:-8px; margin-bottom:14px;}}
    .allocation-card {{
      background:white; border:1px solid {BORDER}; border-radius:15px;
      padding:15px 17px; min-height:100px;
    }}
    div.stButton>button {{border-radius:10px; font-weight:650;}}
    div.stButton>button:hover {{border-color:{GREEN}; color:{GREEN};}}
    [data-testid="stProgressBar"]>div>div {{background:{GREEN};}}
    div[data-testid="stExpander"] {{border:1px solid {BORDER}; border-radius:13px; background:white;}}
    #MainMenu,footer {{visibility:hidden;}}
    </style>
    """,
    unsafe_allow_html=True,
)

# Inject selected-country accent styles after country selection below.
# ============================================================
# 5. SIDEBAR AND COUNTRY PROFILE
# ============================================================

st.sidebar.markdown(
    "<div style='font-size:25px;font-weight:850;color:#20252B;'>🌍 EcoGov</div>"
    "<div style='font-size:12px;color:#73808D;'>Economic Policy Simulator</div>",
    unsafe_allow_html=True,
)

st.sidebar.divider()
st.sidebar.markdown("### 🌐 Country Selection")
st.sidebar.caption("Select a country to explore its economic outlook.")

countries = sorted(features["Country"].dropna().unique())

selected_country = st.sidebar.selectbox(
    "Choose a developing country",
    countries,
)

country_code = get_country_code(selected_country)
country_theme = get_country_theme(country_code)

PRIMARY = country_theme["primary"]
SECONDARY = country_theme["secondary"]

if country_code:

    flag_url = f"https://flagcdn.com/w160/{country_code.lower()}.png"
    st.sidebar.image(flag_url, width=105)

else:

    flag_url = None
    st.sidebar.info("Country flag could not be matched automatically.")

st.sidebar.divider()
st.sidebar.markdown("### About EcoGov")

st.sidebar.caption(
    "An academic economic forecasting and hypothetical policy simulation "
    "platform covering 56 developing countries."
)

st.sidebar.caption(
    "Country-inspired accent colours are used alongside the global pastel palette."
)

# Country accent refinements
st.markdown(
    f"""<style>
    .country-panel {{border-left-color:{PRIMARY}; border-color:{PRIMARY}55;}}
    .country-tag {{border-color:{PRIMARY}35;}}
    div.stButton>button:hover {{border-color:{PRIMARY}; color:{PRIMARY};}}
    </style>""",
    unsafe_allow_html=True,
)


# ============================================================
# 6. MAIN HEADER AND MODEL OUTPUTS
# ============================================================

st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">Explore • Forecast • Simulate</div>
      <h1>🌍 EcoGov</h1>
      <div class="tagline">See the signals. Shape the scenario.</div>
      <p><b>Economic Intelligence & Policy Simulation</b> — explore macroeconomic trends,
      screen for emerging risks, and test how alternative policy priorities could
      change an illustrative economic outlook.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:

    X_gdp, X_stagflation, X_slowdown, current_row, country_data = (
        create_model_inputs(selected_country)
    )

except Exception as error:

    st.error(f"Feature preparation failed: {error}")
    st.stop()


current_year = int(current_row["Year"])
forecast_year = current_year + 1

# Data coverage is read from the actual files rather than hard-coded.
raw_data_path = DATA / "economic_data_long.csv"

if raw_data_path.exists():

    raw_coverage = pd.read_csv(
        raw_data_path,
        usecols=["Country", "Year"],
    )

    raw_start = int(raw_coverage["Year"].min())
    raw_end = int(raw_coverage["Year"].max())
    raw_country_count = int(raw_coverage["Country"].nunique())

else:

    raw_start = int(features["Year"].min())
    raw_end = int(features["Year"].max())
    raw_country_count = int(features["Country"].nunique())


feature_start = int(features["Year"].min())
feature_end = int(features["Year"].max())
feature_country_count = int(features["Country"].nunique())


st.markdown(
    '<div class="coverage-wrap">'
    '<div class="coverage-heading">The Data Behind EcoGov</div>'
    '<div class="coverage-sub">A transparent snapshot of the country coverage and time periods used in the project.</div>'
    '</div>',
    unsafe_allow_html=True,
)


d1, d2, d3, d4 = st.columns(4)

coverage_cards = [
    (
        d1,
        "RAW ECONOMIC PANEL",
        f"{raw_start}–{raw_end}",
        "Annual macroeconomic observations",
        GREEN,
    ),
    (
        d2,
        "FEATURE-ENGINEERED PANEL",
        f"{feature_start}–{feature_end}",
        "Model-ready observations after feature construction",
        BLUE,
    ),
    (
        d3,
        "COUNTRIES COVERED",
        f"{raw_country_count}",
        "Unique countries in the underlying dataset",
        ORANGE,
    ),
    (
        d4,
        "MODEL-READY COUNTRIES",
        f"{feature_country_count}",
        "Countries represented in the feature dataset",
        YELLOW,
    ),
]


for col, label, value, note, accent in coverage_cards:

    with col:

        st.markdown(
            f'<div class="coverage-card">'
            f'<div class="coverage-label">{label}</div>'
            f'<div class="coverage-value">{value}</div>'
            f'<div class="coverage-note">{note}</div>'
            f'<div class="coverage-strip" style="background:{accent};"></div>'
            f'</div>',
            unsafe_allow_html=True,
        )


# Preserve the project's original forecast and classification calculations.
baseline_inflation = float(current_row["Inflation"])
baseline_unemployment = float(current_row["Unemployment"])

baseline_gdp = float(
    models["gdp"].predict(X_gdp)[0]
)

stagflation_probability = float(
    models["stagflation"].predict_proba(X_stagflation)[0, 1]
)

slowdown_probability = float(
    models["slowdown"].predict_proba(X_slowdown)[0, 1]
)

stagflation_alert = (
    stagflation_probability >= STAGFLATION_THRESHOLD
)

slowdown_alert = (
    slowdown_probability >= SLOWDOWN_THRESHOLD
)


flag_html = (
    f'<img src="{flag_url}" style="width:58px;height:auto;border-radius:5px;'
    f'box-shadow:0 2px 7px rgba(0,0,0,.12);vertical-align:middle;margin-right:13px;">'
    if flag_url
    else "🌍 "
)


st.markdown(
    f"""
    <div class="country-panel">
      <div>{flag_html}<span class="country-name">{selected_country}</span></div>
      <div class="country-sub">Country Economic Profile</div>
      <span class="tag">📅 Latest data: {current_year}</span>
      <span class="tag">🔮 Forecast year: {forecast_year}</span>
      <span class="tag">🌍 Developing economy</span>
    </div>
    """,
    unsafe_allow_html=True,
)


st.subheader("Economic Forecast Overview")

st.markdown(
    '<div class="section-note">'
    'Latest observed values and one-year-ahead model estimates.'
    '</div>',
    unsafe_allow_html=True,
)


c1, c2, c3 = st.columns(3)

forecast_cards = [
    (
        c1,
        "📈",
        "INFLATION FORECAST",
        baseline_inflation,
        ORANGE,
        LIGHT_ORANGE,
        "Persistence-based estimate",
    ),
    (
        c2,
        "📈" if baseline_gdp >= 0 else "📉",
        "GDP GROWTH FORECAST",
        baseline_gdp,
        GREEN if baseline_gdp >= 0 else RED,
        LIGHT_GREEN if baseline_gdp >= 0 else LIGHT_RED,
        "XGBoost machine learning forecast",
    ),
    (
        c3,
        "👥",
        "UNEMPLOYMENT FORECAST",
        baseline_unemployment,
        BLUE,
        LIGHT_BLUE,
        "Persistence-based estimate",
    ),
]


for col, icon, label, value, accent, tint, note in forecast_cards:

    with col:

        st.markdown(
            f"""
            <div class="forecast-card">
              <div style="font-size:23px;background:{tint};width:43px;height:43px;
                          display:flex;align-items:center;justify-content:center;border-radius:12px;">
                {icon}
              </div>
              <div class="forecast-label" style="margin-top:12px;">{label}</div>
              <div class="forecast-value">{value:.2f}%</div>
              <div class="forecast-note">{note}<br>Forecast year: {forecast_year}</div>
              <div class="accent" style="background:{accent};"></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ============================================================
# 7. ECONOMIC RISK DASHBOARD
# ============================================================

st.divider()
st.subheader("Economic Risk Dashboard")

st.markdown(
    '<div class="section-note">'
    'Classifier-generated screening signals for potential macroeconomic risks.'
    '</div>',
    unsafe_allow_html=True,
)


def get_risk_display(probability, threshold):
    """Return a visual risk level; the model's classification threshold is unchanged."""

    if probability >= threshold:
        return "high", "🚨", "High risk signal", RED, LIGHT_RED

    elif probability >= threshold * 0.5:
        return "moderate", "⚠️", "Moderate risk signal", GOLD, LIGHT_YELLOW

    return "low", "🟢", "Low risk signal", EMERALD, LIGHT_EMERALD


stag_level, stag_emoji, stag_label, stag_color, stag_tint = get_risk_display(
    stagflation_probability,
    STAGFLATION_THRESHOLD,
)

slow_level, slow_emoji, slow_label, slow_color, slow_tint = get_risk_display(
    slowdown_probability,
    SLOWDOWN_THRESHOLD,
)


risk1, risk2 = st.columns(2)

with risk1:

    with st.container(border=True):

        st.markdown(f"### {stag_emoji} Stagflation Risk")

        st.metric(
            "Model probability score",
            f"{stagflation_probability * 100:.1f}%",
        )

        st.progress(
            float(np.clip(stagflation_probability, 0, 1))
        )

        st.markdown(
            f'<div style="background:{stag_tint};border-left:5px solid {stag_color};'
            f'padding:11px 14px;border-radius:10px;font-weight:750;color:{BLACK};">'
            f'{stag_emoji} {stag_label}</div>',
            unsafe_allow_html=True,
        )

        st.caption(
            f"Classification threshold: {STAGFLATION_THRESHOLD * 100:.0f}%"
        )


with risk2:

    with st.container(border=True):

        st.markdown(f"### {slow_emoji} Growth Slowdown Risk")

        st.metric(
            "Model probability score",
            f"{slowdown_probability * 100:.1f}%",
        )

        st.progress(
            float(np.clip(slowdown_probability, 0, 1))
        )

        st.markdown(
            f'<div style="background:{slow_tint};border-left:5px solid {slow_color};'
            f'padding:11px 14px;border-radius:10px;font-weight:750;color:{BLACK};">'
            f'{slow_emoji} {slow_label}</div>',
            unsafe_allow_html=True,
        )

        st.caption(
            f"Classification threshold: {SLOWDOWN_THRESHOLD * 100:.0f}%"
        )


st.caption(
    "These are classifier-generated scores, not guaranteed event probabilities. "
    "Both classifiers have substantial false-positive rates in held-out testing. "
    "Signals should be treated as preliminary screening indicators."
)


# ============================================================
# 8. HISTORICAL PERFORMANCE — THREE SEPARATE CHART WINDOWS
# ============================================================

st.divider()
st.subheader("Historical Economic Performance")

st.markdown(
    '<div class="section-note">'
    'Each indicator has its own chart window and vertical scale for clearer interpretation.'
    '</div>',
    unsafe_allow_html=True,
)

history = country_data.sort_values("Year").copy()

chart_specs = [
    (
        "Inflation",
        "Inflation",
        ORANGE,
        LIGHT_ORANGE,
        "Inflation rate (%)",
        "Price-level pressure over time",
    ),
    (
        "GDP Growth",
        "GDP_growth",
        GREEN,
        LIGHT_GREEN,
        "GDP growth rate (%)",
        "Annual output growth over time",
    ),
    (
        "Unemployment",
        "Unemployment",
        BLUE,
        LIGHT_BLUE,
        "Unemployment rate (%)",
        "Labour-market conditions over time",
    ),
]


for display_name, column, color, tint, axis_title, description in chart_specs:

    with st.container(border=True):

        head_col, info_col = st.columns([3, 1])

        with head_col:

            st.markdown(f"### {display_name}")
            st.caption(description)

        with info_col:

            st.markdown(
                f'<div style="background:{tint};border-radius:12px;padding:9px 12px;'
                f'text-align:center;color:{BLACK};font-size:11px;font-weight:750;">'
                f'{int(history["Year"].min())} — {int(history["Year"].max())}</div>',
                unsafe_allow_html=True,
            )

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=history["Year"],
                y=history[column],
                mode="lines+markers",
                name=display_name,
                line=dict(
                    color=color,
                    width=3.5,
                    shape="spline",
                ),
                marker=dict(
                    size=6,
                    color=color,
                    line=dict(
                        color="white",
                        width=1.5,
                    ),
                ),
                fill="tozeroy",
                fillcolor=color + "18",
                hovertemplate=(
                    "Year: %{x}<br>"
                    "Value: %{y:.2f}%"
                    "<extra></extra>"
                ),
            )
        )

        fig.update_layout(
            template="plotly_white",
            height=310,
            hovermode="x unified",
            xaxis_title="Year",
            yaxis_title=axis_title,
            margin=dict(l=18, r=18, t=12, b=18),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="white",
            font=dict(color=BLACK),
            showlegend=False,
            xaxis=dict(
                showgrid=False,
                linecolor="#E5EBEF",
            ),
            yaxis=dict(
                gridcolor="#EDF1F3",
                zerolinecolor="#DCE4E9",
            ),
        )

        st.plotly_chart(
            fig,
            width="stretch",
        )


st.caption(
    "Historical values are observed data. Each indicator uses its own vertical scale; "
    "compare trends rather than raw chart heights."
)


# ============================================================
# 9. POLICY ALLOCATION SIMULATOR
# ============================================================

st.divider()
st.subheader("🎛️ Policy Allocation Simulator")

st.markdown(
    "Distribute **100 hypothetical policy units** across five policy areas."
)

st.caption(
    "Policy units represent hypothetical policy intensity, not actual money "
    "or government budget percentages. Business loans automatically receive "
    "whatever units remain."
)


defaults = {
    "education_units": 20,
    "monetary_units": 20,
    "infrastructure_units": 20,
    "healthcare_units": 20,
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# Clamp stored values before rendering sliders, keeping the total valid.
st.session_state["education_units"] = int(
    np.clip(st.session_state["education_units"], 0, 100)
)

remaining = 100 - st.session_state["education_units"]

st.session_state["monetary_units"] = int(
    np.clip(st.session_state["monetary_units"], 0, remaining)
)

remaining -= st.session_state["monetary_units"]

st.session_state["infrastructure_units"] = int(
    np.clip(st.session_state["infrastructure_units"], 0, remaining)
)

remaining -= st.session_state["infrastructure_units"]

st.session_state["healthcare_units"] = int(
    np.clip(st.session_state["healthcare_units"], 0, remaining)
)


# Sequential controls ensure the five areas always add to exactly 100.
alloc_left, alloc_right = st.columns(2)

with alloc_left:

    with st.container(border=True):

        st.markdown("#### 🏫 Education")

        education = st.slider(
            "Education units",
            0,
            100,
            key="education_units",
        )

    with st.container(border=True):

        st.markdown("#### 🏦 Interest-rate tightening")

        monetary = st.slider(
            "Interest-rate tightening units",
            0,
            100 - education,
            key="monetary_units",
        )

    remaining_after_monetary = 100 - education - monetary

    with st.container(border=True):

        st.markdown("#### 🏗️ Infrastructure")

        infrastructure = st.slider(
            "Infrastructure units",
            0,
            remaining_after_monetary,
            key="infrastructure_units",
        )


remaining_after_infrastructure = (
    100 - education - monetary - infrastructure
)

with alloc_right:

    with st.container(border=True):

        st.markdown("#### 🏥 Healthcare")

        healthcare = st.slider(
            "Healthcare units",
            0,
            remaining_after_infrastructure,
            key="healthcare_units",
        )


business_loans = (
    100 - education - monetary - infrastructure - healthcare
)


allocations = {
    "Education": education,
    "Interest-rate tightening": monetary,
    "Infrastructure": infrastructure,
    "Healthcare": healthcare,
    "Business loans": business_loans,
}

total_allocated = sum(allocations.values())


# Live allocation status and clear remaining-unit display.
st.markdown("### Allocation balance")

balance1, balance2, balance3 = st.columns(3)

balance1.metric(
    "Total allocated",
    f"{total_allocated} / 100",
)

balance2.metric(
    "Business loans (automatic)",
    f"{business_loans} units",
)

balance3.metric(
    "Unallocated units",
    f"{100 - total_allocated} units",
)

st.progress(total_allocated / 100)


allocation_df = pd.DataFrame({
    "Policy Area": list(allocations.keys()),
    "Policy Units": list(allocations.values()),
    "Allocation Share": [
        f"{v:.0f}%"
        for v in allocations.values()
    ],
})


alloc_summary, alloc_chart = st.columns([1, 1.5])

with alloc_summary:

    st.dataframe(
        allocation_df,
        hide_index=True,
        width="stretch",
    )


with alloc_chart:

    alloc_fig = go.Figure(
        data=[
            go.Pie(
                labels=list(allocations.keys()),
                values=list(allocations.values()),
                hole=0.58,
                marker=dict(
                    colors=[
                        EMERALD,
                        GOLD,
                        ORANGE,
                        BLUE,
                        LIGHT_GREY,
                    ],
                    line=dict(
                        color="white",
                        width=3,
                    ),
                ),
                textinfo="label+percent",
                hovertemplate=(
                    "<b>%{label}</b><br>"
                    "Units: %{value}<br>"
                    "Share: %{percent}"
                    "<extra></extra>"
                ),
            )
        ]
    )

    alloc_fig.update_layout(
        title="Policy Allocation Distribution",
        template="plotly_white",
        height=370,
        showlegend=False,
        margin=dict(l=15, r=15, t=55, b=15),
        font=dict(color=BLACK),
    )

    st.plotly_chart(
        alloc_fig,
        width="stretch",
    )


# ============================================================
# 10. POLICY ASSUMPTIONS — UNCHANGED
# ============================================================

policy_effects = {
    "Education": {
        "Inflation": -0.05,
        "GDP Growth": 0.50,
        "Unemployment": -0.20,
    },
    "Interest-rate tightening": {
        "Inflation": -1.20,
        "GDP Growth": -0.70,
        "Unemployment": 0.15,
    },
    "Infrastructure": {
        "Inflation": 0.15,
        "GDP Growth": 1.00,
        "Unemployment": -0.30,
    },
    "Healthcare": {
        "Inflation": 0.05,
        "GDP Growth": 0.35,
        "Unemployment": -0.15,
    },
    "Business loans": {
        "Inflation": 0.30,
        "GDP Growth": 0.80,
        "Unemployment": -0.40,
    },
}


def calculate_policy_impact():

    impact = {
        "Inflation": 0.0,
        "GDP Growth": 0.0,
        "Unemployment": 0.0,
    }

    for policy, units in allocations.items():

        share = units / 100

        for indicator in impact:

            impact[indicator] += (
                share * policy_effects[policy][indicator]
            )

    return impact


policy_impact = calculate_policy_impact()

scenario_inflation = (
    baseline_inflation + policy_impact["Inflation"]
)

scenario_gdp = (
    baseline_gdp + policy_impact["GDP Growth"]
)

scenario_unemployment = (
    baseline_unemployment + policy_impact["Unemployment"]
)

# ============================================================
# 11. POLICY SCENARIO RESULTS
# ============================================================

st.divider()
st.subheader("📊 Policy Scenario Results")

st.markdown(
    '<div class="section-note">'
    'Compare the original model forecasts with the hypothetical policy-adjusted scenario.'
    '</div>',
    unsafe_allow_html=True,
)


r1, r2, r3 = st.columns(3)

r1.metric(
    "Scenario Inflation",
    f"{scenario_inflation:.2f}%",
    delta=f"{policy_impact['Inflation']:+.2f} pp",
    delta_color="inverse",
)

r2.metric(
    "Scenario GDP Growth",
    f"{scenario_gdp:.2f}%",
    delta=f"{policy_impact['GDP Growth']:+.2f} pp",
)

r3.metric(
    "Scenario Unemployment",
    f"{scenario_unemployment:.2f}%",
    delta=f"{policy_impact['Unemployment']:+.2f} pp",
    delta_color="inverse",
)


comparison = pd.DataFrame({
    "Indicator": [
        "Inflation",
        "GDP Growth",
        "Unemployment",
    ],
    "Baseline Forecast": [
        baseline_inflation,
        baseline_gdp,
        baseline_unemployment,
    ],
    "Policy Scenario": [
        scenario_inflation,
        scenario_gdp,
        scenario_unemployment,
    ],
})


comparison_fig = go.Figure()

comparison_fig.add_trace(
    go.Bar(
        name="Baseline Forecast",
        x=comparison["Indicator"],
        y=comparison["Baseline Forecast"],
        marker_color=BLUE,
    )
)

comparison_fig.add_trace(
    go.Bar(
        name="Policy Scenario",
        x=comparison["Indicator"],
        y=comparison["Policy Scenario"],
        marker_color=GREEN,
    )
)


comparison_fig.update_layout(
    title="Baseline Forecast vs Policy Scenario",
    template="plotly_white",
    barmode="group",
    yaxis_title="Percentage (%)",
    height=420,
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1,
    ),
    margin=dict(l=20, r=20, t=75, b=20),
    font=dict(color=BLACK),
    yaxis=dict(gridcolor="#EDF1F3"),
    xaxis=dict(showgrid=False),
)

st.plotly_chart(
    comparison_fig,
    width="stretch",
)


st.subheader("Policy Impact Breakdown")

impact_df = pd.DataFrame({
    "Economic Indicator": [
        "Inflation",
        "GDP Growth",
        "Unemployment",
    ],
    "Hypothetical Change (percentage points)": [
        policy_impact["Inflation"],
        policy_impact["GDP Growth"],
        policy_impact["Unemployment"],
    ],
})

st.dataframe(
    impact_df,
    hide_index=True,
    width="stretch",
)


# ============================================================
# 12. PROJECT METHODOLOGY, MODEL DEVELOPMENT AND LIMITATIONS
# ============================================================

st.divider()
st.subheader("📚 Project Methodology & Machine Learning Workflow")

st.markdown(
    '<div class="section-note">'
    'A concise account of the data, feature engineering, model families, '
    'evaluation design and simulator assumptions.'
    '</div>',
    unsafe_allow_html=True,
)


m1, m2, m3 = st.columns(3)

m1.metric("Model families explored", "5")
m2.metric("Core macroeconomic indicators", "3")
m3.metric("Feature groups", "3")


st.caption(
    "The five figure counts distinct model families/approaches explored across the project: "
    "persistence baselines, ARIMA, Random Forest, XGBoost and Logistic Regression. "
    "It is not a count of every hyperparameter configuration or fitted model run."
)


with st.container(border=True):

    st.markdown("### 1. Data collection and panel construction")

    st.write(
        f"The underlying annual panel currently covers **{raw_start}–{raw_end}** and "
        f"**{raw_country_count} countries**, subject to the source file available in the data folder. "
        f"The model-ready feature panel covers **{feature_start}–{feature_end}** and "
        f"**{feature_country_count} countries**. The three core indicators are inflation, "
        "GDP growth and unemployment. Earlier observations are retained to construct "
        "lagged and rolling features before the model evaluation window."
    )


with st.container(border=True):

    st.markdown("### 2. Feature engineering")

    st.write(
        "The original predictor set contains 11 macroeconomic features: the three current "
        "indicators, two annual lags for each indicator, historical average inflation, "
        "and potential growth. The expanded predictor set adds seven engineered variables, "
        "bringing the macroeconomic feature count to 18 before country indicators."
    )

    st.markdown(
        "- **Lag features:** one-year and two-year lags of inflation, GDP growth and unemployment.\n"
        "- **Historical/rolling measures:** historical inflation average, three-year average GDP growth and three-year average unemployment.\n"
        "- **Volatility measures:** inflation volatility and GDP-growth volatility.\n"
        "- **Change measures:** inflation acceleration, GDP-growth change and unemployment change.\n"
        "- **Country representation:** country dummy variables allow models to account for country-specific patterns."
    )

    st.write(
        "Feature construction is intended to use information available up to the prediction year. "
        "The training and evaluation split is chronological to reduce look-ahead leakage."
    )


with st.container(border=True):

    st.markdown("### 3. Model families and selection")

    st.markdown(
        "| Model family / approach | Role in the project |\n"
        "|---|---|\n"
        "| Persistence baseline | Benchmark for inflation and unemployment forecasts; compares a forecast with the latest observed value. |\n"
        "| ARIMA | Time-series forecasting experiment, estimated separately by country and indicator; candidate orders were compared using training data. |\n"
        "| Random Forest | Non-linear supervised forecasting benchmark and tuning experiment. |\n"
        "| XGBoost | Non-linear forecasting model; the retained GDP-growth forecast model in the dashboard. Also evaluated in classification experiments. |\n"
        "| Logistic Regression | Final classifiers for stagflation and growth-slowdown screening. |"
    )

    st.write(
        "The deployed dashboard retains the selected GDP-growth XGBoost model, persistence "
        "forecasts for inflation and unemployment, and the two final Logistic Regression "
        "classifiers. ARIMA and alternative machine-learning models were evaluated as "
        "experiments and are not substituted into the live dashboard."
    )


with st.container(border=True):

    st.markdown("### 4. Classification targets and evaluation")

    st.write(
        "The stagflation classifier uses the expanded feature set; the growth-slowdown "
        "classifier uses the original feature set. Development data covers 2004–2021 and "
        "the held-out test period covers 2022–2024. Thresholds are 0.47 for stagflation "
        "and 0.30 for growth slowdown."
    )

    perf = pd.DataFrame([
        {
            "Classifier": "Stagflation",
            "Threshold": 0.47,
            "Accuracy": "70.83%",
            "Precision": "16.67%",
            "Recall": "47.06%",
            "F1": "24.62%",
            "ROC-AUC": "0.7304",
            "PR-AUC": "0.3664",
        },
        {
            "Classifier": "Growth slowdown",
            "Threshold": 0.30,
            "Accuracy": "46.43%",
            "Precision": "25.83%",
            "Recall": "96.88%",
            "F1": "40.79%",
            "ROC-AUC": "0.8132",
            "PR-AUC": "0.5744",
        },
    ])

    st.dataframe(
        perf,
        hide_index=True,
        width="stretch",
    )

    st.caption(
        "The stagflation classifier detected 8 of 17 observed test events; "
        "the slowdown classifier detected 31 of 32. Both produce false positives, "
        "so scores are preliminary screening signals rather than definitive predictions."
    )


with st.container(border=True):

    st.markdown("### 5. Policy simulator methodology")

    st.write(
        "The simulator distributes 100 hypothetical policy-intensity units across education, "
        "interest-rate tightening, infrastructure, healthcare and business loans. Each policy "
        "coefficient represents the assumed percentage-point change if all 100 units were "
        "allocated to that policy. Mixed allocations combine the assumed effects proportionally."
    )

    st.write(
        "These coefficients are illustrative assumptions, not regression estimates or causal "
        "effects. The risk classifier scores remain baseline outputs and are not recalculated "
        "after the hypothetical policy allocation."
    )

    st.markdown(
        "**Illustrative policy coefficients (percentage-point change at 100 units)**"
    )

    st.dataframe(
        pd.DataFrame(policy_effects).T,
        width="stretch",
    )


with st.expander("Limitations and interpretation"):

    st.markdown(
        "- The underlying sample is a multi-country annual panel; data availability may differ by country and indicator.\n"
        "- Forecast performance varies across indicators. Persistence can be a strong benchmark for some series.\n"
        "- Classifier performance is affected by class imbalance and false positives, particularly for stagflation.\n"
        "- The test window is limited to 2022–2024; performance may change under other economic conditions.\n"
        "- The policy simulator is static and does not model implementation lags, policy interactions, fiscal constraints or country-specific transmission mechanisms.\n"
        "- Education and healthcare may operate over longer horizons than the one-year scenario shown here."
    )


# ============================================================
# 13. FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center;padding:12px 5px 20px;color:#73808D;font-size:12px;">
      <b style="color:#20252B;">EcoGov_56</b><br>
      Economic Intelligence • Forecasting • Hypothetical Policy Simulation<br>
      Exploring macroeconomic patterns across developing economies
    </div>
    """,
    unsafe_allow_html=True,
)

