import os
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import math
import sqlite3
import io
import openai
from openai import OpenAI
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

# ==========================================
# 1. INITIALIZATION & CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="ZipCost | Living Expense Estimator",
    page_icon="🏙️",
    layout="wide"
)

st.markdown("""
    <style>
    :root {
        --primary-color: #2563EB;
    }

    /* Dead-center, compact, responsive welcome lightbox */
    div[data-testid="stDialog"] div[data-baseweb="modal"] {
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        padding: 1rem !important;
    }

    div[data-testid="stDialog"] div[role="dialog"] {
        width: min(92vw, 450px) !important;
        max-width: 450px !important;
        margin: auto !important;
        border-radius: 14px !important;
        border: 1px solid rgba(59, 130, 246, 0.25) !important;
        box-shadow: 0 20px 45px rgba(0, 0, 0, 0.35) !important;
    }

    /* Replace default Streamlit coral-red accents with clean Cobalt Blue */
    button[kind="primary"],
    div[data-testid="stBaseButton-primary"] > button {
        background-color: #2563EB !important;
        border-color: #2563EB !important;
        color: #FFFFFF !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        transition: background-color 0.2s ease, border-color 0.2s ease;
    }

    button[kind="primary"]:hover,
    div[data-testid="stBaseButton-primary"] > button:hover {
        background-color: #1D4ED8 !important;
        border-color: #1D4ED8 !important;
        color: #FFFFFF !important;
    }

    button[kind="secondary"]:hover,
    div[data-testid="stBaseButton-secondary"] > button:hover {
        border-color: #3B82F6 !important;
        color: #3B82F6 !important;
    }

    /* Sliders, radios, toggles & input focus rings in Blue */
    div[data-testid="stSlider"] div[role="slider"] {
        background-color: #2563EB !important;
        border-color: #2563EB !important;
    }

    div[data-testid="stSlider"] div[data-testid="stSliderThumbValue"] {
        color: #3B82F6 !important;
    }

    div[data-testid="stSlider"] div[data-baseweb="slider"] > div > div > div {
        background-color: #2563EB !important;
    }

    div[data-testid="stRadio"] input[type="radio"]:checked + div {
        background-color: #2563EB !important;
        border-color: #2563EB !important;
    }

    div[data-baseweb="radio"] > div:first-child {
        border-color: #3B82F6 !important;
    }

    label[data-baseweb="checkbox"] input:checked + div {
        background-color: #2563EB !important;
        border-color: #2563EB !important;
    }

    div[data-baseweb="input"]:focus-within,
    div[data-baseweb="select"] > div:focus-within {
        border-color: #3B82F6 !important;
        box-shadow: 0 0 0 1px #3B82F6 !important;
    }

    /* Center navigation tabs across full main canvas */
    div[data-testid="stTabs"] {
        width: 100%;
    }

    div[data-testid="stTabs"] > div:first-child {
        width: 100%;
        display: flex;
        justify-content: center;
    }

    div[data-testid="stTabs"] div[data-baseweb="tab-list"] {
        width: 100% !important;
        display: flex !important;
        justify-content: center !important;
        flex-wrap: wrap;
        gap: 1.5rem;
    }

    div[data-testid="stTabs"] button[data-baseweb="tab"] {
        padding-left: 0.75rem;
        padding-right: 0.75rem;
    }

    div[data-testid="stTabs"] button[data-baseweb="tab"] p {
        font-size: 0.98rem;
        font-weight: 600;
    }

    div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"],
    div[data-testid="stTabs"] button[data-baseweb="tab"]:hover {
        color: #3B82F6 !important;
    }

    div[data-testid="stTabs"] div[data-baseweb="tab-highlight"] {
        background-color: #3B82F6 !important;
    }

    /* Theme-adaptive KPI metric cards (high contrast in both Light & Dark mode) */
    div[data-testid="stMetric"] {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 10px;
        padding: 0.85rem 1rem;
    }
    </style>
""", unsafe_allow_html=True)


# ==========================================
# 1.5. WELCOME LIGHTBOX MODAL
# ==========================================
@st.dialog("🏙️ Welcome to ZipCost", width="small")
def show_welcome_modal():
    st.markdown(
        "Estimate monthly or annual **non-mortgage living expenses** across "
        "**Harris, Fort Bend, and Galveston Counties**."
    )
    st.markdown("""
    * **💰 Localized Costs:** Groceries, utilities, HOA, and TWIA coastal surcharges
    * **🧭 Spatial Arbitrage:** Nearby lower-cost ZIPs without MUD taxes or coastal fees
    * **📈 5-Year Outlook:** Inflation scenarios, flood risk, and PDF briefings
    """)
    st.caption("Enter any 5-digit tri-county ZIP code in the sidebar or pick a sample ZIP to begin.")
    if st.button("Get Started", type="primary", use_container_width=True):
        st.rerun()


def set_sample_zip(sample_zip: str):
    st.session_state["zip_input"] = sample_zip


# ==========================================
# 2. CACHED RESOURCE LOADING & DATABASE
# ==========================================
@st.cache_resource(show_spinner=False)
def load_model(model_path: str):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at '{model_path}'.")
    loaded_model = joblib.load(model_path)
    # Warm up XGBoost C++ thread pool once at startup to eliminate cold-start latency
    warmup_df = pd.DataFrame([{
        'sqft': 1500,
        'occupants': 2,
        'pct_area_100yr_flood': 1.0,
        'twia_mandatory': 0,
        'water_mud_flag': 0,
        'houston_cpi_food_scalar': 1.0,
        'effective_tax_rate_pct': 2.2,
        'five_year_pop_growth_pct': 0.0
    }])
    loaded_model.predict(warmup_df)
    return loaded_model


@st.cache_data(show_spinner=False)
def load_all_db_data(db_path: str):
    """Loads all data from SQLite into Pandas for the Spatial Arbitrage Engine."""
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Database not found at '{db_path}'.")
    conn = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM zip_data", conn)
    conn.close()
    
    if 'zip_code' in df.columns:
        df['zip_code'] = df['zip_code'].astype(str).str.zfill(5)
    return df


@st.cache_data(show_spinner=False)
def query_single_zip(db_path: str, zip_query: str):
    """Executes a cached, parameterized SQL query to fetch a specific ZIP code."""
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Database not found at '{db_path}'.")
        
    conn = sqlite3.connect(db_path)
    query = "SELECT * FROM zip_data WHERE zip_code = ?"
    df = pd.read_sql(query, conn, params=(zip_query,))
    conn.close()
    
    if not df.empty and 'zip_code' in df.columns:
        df['zip_code'] = df['zip_code'].astype(str).str.zfill(5)
    return df


# ==========================================
# 3. SPATIAL ARBITRAGE MATH ENGINE
# ==========================================
def calc_geo_distance_miles(lat1, lon1, lat2, lon2):
    if pd.isna(lat1) or pd.isna(lat2): 
        return 999.0
    lon1, lat1, lon2, lat2 = map(math.radians, [lon1, lat1, lon2, lat2])
    a = math.sin((lat2 - lat1)/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1)/2)**2
    return 2 * math.asin(math.sqrt(a)) * 3958.8


def find_nearest_arbitrage_zip(df, target_row):
    target_zip = target_row['zip_code']
    target_twia = int(target_row.get('twia_mandatory', 0))
    target_mud = int(target_row.get('water_mud_flag', 0))
    target_flood = float(target_row.get('pct_area_100yr_flood', 0.0))
    target_lat = target_row.get('latitude', 0.0)
    target_lon = target_row.get('longitude', 0.0)

    candidates = df[df['zip_code'] != target_zip].copy()
    if candidates.empty: 
        return target_row, "none"

    candidates['geo_dist_miles'] = candidates.apply(
        lambda r: calc_geo_distance_miles(target_lat, target_lon, r.get('latitude', 0.0), r.get('longitude', 0.0)), axis=1
    )

    if target_twia == 1:
        ideal = candidates[(candidates.get('twia_mandatory', 0) == 0) & (candidates.get('water_mud_flag', 0) == 0)]
        if not ideal.empty: 
            return ideal.sort_values(by=['geo_dist_miles']).iloc[0], "cost_governance"
    if target_mud == 1:
        no_mud = candidates[(candidates.get('water_mud_flag', 0) == 0) & (candidates.get('twia_mandatory', 0) == 0)]
        if not no_mud.empty: 
            return no_mud.sort_values(by=['geo_dist_miles']).iloc[0], "mud_only"
    if target_flood > 5.0:
        lower_flood = candidates[(candidates.get('twia_mandatory', 0) == 0) & (candidates.get('pct_area_100yr_flood', target_flood) < target_flood)]
        if not lower_flood.empty: 
            return lower_flood.sort_values(by=['geo_dist_miles']).iloc[0], "flood_mitigation"

    return target_row, "optimal"


# ==========================================
# 4. DETERMINISTIC TWIA SURCHARGE ENGINE
# ==========================================
def calculate_twia_surcharge(twia_flag, multiplier):
    return 125.0 * multiplier if twia_flag == 1 else 0.0


# ==========================================
# 4.5. EXECUTIVE PDF REPORT GENERATOR & AI
# ==========================================
def generate_ai_narrative(city, total, food, utils, twia, is_optimal, alt_zip=None, alt_city=None, alt_total=0.0, horizon_label="Monthly"):
    """Calls OpenAI to generate a short, insightful summary of the costs, including arbitrage comparisons."""
    try:
        if "OPENAI_API_KEY" not in st.secrets:
            return "AI Summary unavailable: OPENAI_API_KEY secret is not configured in Streamlit Cloud."
            
        client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])
        
        base_prompt = f"""
        Write a concise, 3-sentence executive summary for a ZipCost living expense report in {city}.
        The total {horizon_label.lower()} non-mortgage cost is ${total:,.2f}. 
        Groceries are ${food:,.2f}, Utilities are ${utils:,.2f}, and Coastal Insurance is ${twia:,.2f}.
        Keep it professional, analytical, and mention if the coastal insurance is a significant burden. 
        """
        if not is_optimal:
            base_prompt += f"Also explicitly mention that migrating to nearby ZIP {alt_zip} ({alt_city}) would lower total non-mortgage costs to ${alt_total:,.2f}. Do not use bullet points or welcome greetings."
        else:
            base_prompt += "Also state that this is an optimal governance zone with no recommended arbitrage migrations. Do not use bullet points or welcome greetings."

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": base_prompt}],
            max_tokens=150,
            temperature=0.5
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"AI Summary unavailable at this time. (Error: {e})"


def generate_pdf_report(zip_code, city, archetype, pop_growth, total_cost, food, utils, twia, hoa, 
                        is_optimal, alt_zip, alt_city, alt_total, alt_food, alt_utils, alt_twia, alt_hoa, ai_summary="", horizon_label="Monthly"):
    """Generates a premium, enterprise-styled PDF executive summary with dynamic layout sizing."""
    buffer = io.BytesIO()
    p = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter
    
    # --- 1. Dark Header Block ---
    p.setFillColorRGB(0.1, 0.12, 0.17) 
    p.rect(0, height - 100, width, 100, fill=1, stroke=0)
    
    p.setFillColorRGB(1, 1, 1) 
    p.setFont("Helvetica-Bold", 22)
    p.drawString(40, height - 45, "ZipCost | Non-Mortgage Living Expense Estimate")
    
    p.setFont("Helvetica", 12)
    p.setFillColorRGB(0.7, 0.8, 0.9) 
    p.drawString(40, height - 70, f"Target Profile: ZIP {zip_code} | {city} ({horizon_label} View)")
    
    # --- 2. Classification & Growth ---
    p.setFillColorRGB(0, 0, 0)
    p.setFont("Helvetica-Bold", 12)
    p.drawString(40, height - 130, "Regional Classification:")
    p.setFont("Helvetica", 12)
    p.drawString(200, height - 130, archetype)
    
    p.setFont("Helvetica-Bold", 12)
    p.drawString(40, height - 150, "5-Year Pop Growth:")
    p.setFont("Helvetica", 12)
    
    if pop_growth > 0:
        p.setFillColorRGB(0.1, 0.6, 0.1) 
    else:
        p.setFillColorRGB(0.8, 0.1, 0.1) 
    p.drawString(200, height - 150, f"{pop_growth:+.1f}%")
    p.setFillColorRGB(0, 0, 0) 
    
    # --- 3. Cost Breakdown Table ---
    y_pos = height - 190
    p.setLineWidth(1.5)
    p.setStrokeColorRGB(0.2, 0.2, 0.2)
    p.line(40, y_pos, width - 40, y_pos)
    
    y_pos -= 20
    p.setFont("Helvetica-Bold", 14)
    p.drawString(40, y_pos, f"Itemized {horizon_label} Cost Breakdown")
    
    # Table Headers
    p.setFont("Helvetica-Bold", 11)
    p.drawRightString(width - 150, y_pos, f"Target ({zip_code})")
    if not is_optimal:
        p.drawRightString(width - 40, y_pos, "Arbitrage Alt.")
        p.setFont("Helvetica-Oblique", 9)
        p.setFillColorRGB(0.4, 0.4, 0.4)
        p.drawRightString(width - 40, y_pos - 12, f"ZIP {alt_zip}")
        p.setFillColorRGB(0, 0, 0)
        
    y_pos -= 25
    p.setLineWidth(0.5)
    p.setStrokeColorRGB(0.7, 0.7, 0.7)
    p.line(40, y_pos, width - 40, y_pos)
    y_pos -= 20
    
    # Rows with Zebra Striping
    items = [
        ("Estimated Groceries & Food", food, alt_food),
        ("Estimated Utilities (Power/Water/Gas)", utils, alt_utils),
        ("Mandatory TWIA Coastal Surcharge", twia, alt_twia),
        ("Optional HOA / Maintenance", hoa, alt_hoa)
    ]
    
    p.setFont("Helvetica", 11)
    for i, (label, tgt_val, alt_val) in enumerate(items):
        if i % 2 == 0:
            p.setFillColorRGB(0.97, 0.97, 0.97) 
            p.rect(40, y_pos - 7, width - 80, 24, fill=1, stroke=0)
        
        p.setFillColorRGB(0, 0, 0)
        p.drawString(45, y_pos, label)
        p.drawRightString(width - 150, y_pos, f"${tgt_val:,.2f}")
        if not is_optimal:
            p.drawRightString(width - 40, y_pos, f"${alt_val:,.2f}")
        y_pos -= 20
        
    # Total Row (Dark Bar)
    y_pos -= 5
    p.setFillColorRGB(0.1, 0.12, 0.17) 
    p.rect(40, y_pos - 20, width - 80, 30, fill=1, stroke=0)
    
    p.setFillColorRGB(1, 1, 1)
    p.setFont("Helvetica-Bold", 12)
    p.drawString(45, y_pos - 10, f"TOTAL ESTIMATED {horizon_label.upper()} COST")
    p.drawRightString(width - 150, y_pos - 10, f"${total_cost:,.2f}")
    if not is_optimal:
        p.drawRightString(width - 40, y_pos - 10, f"${alt_total:,.2f}")
        
    y_pos -= 45 
    
    # Savings Highlight Callout
    p.setFillColorRGB(0, 0, 0)
    if not is_optimal:
        savings = total_cost - alt_total
        box_width = 240
        
        p.setFillColorRGB(0.9, 0.98, 0.9) 
        p.setStrokeColorRGB(0.2, 0.8, 0.2) 
        p.rect(width - 40 - box_width, y_pos - 22, box_width, 34, fill=1, stroke=1)
        
        p.setFillColorRGB(0.1, 0.5, 0.1) 
        p.setFont("Helvetica-Bold", 12)
        p.drawRightString(width - 55, y_pos - 10, f"Est. {horizon_label} Savings: ${savings:,.2f}")
    else:
        p.setFont("Helvetica-Oblique", 10)
        p.setFillColorRGB(0.4, 0.4, 0.4)
        p.drawRightString(width - 40, y_pos - 10, "Optimal Governance Zone: No arbitrage required.")
        
    p.setFillColorRGB(0, 0, 0)
    
    # --- 4. AI Narrative Summary (Dynamic Blockquote) ---
    if ai_summary:
        y_pos -= 60
        p.setFont("Helvetica-Bold", 14)
        p.drawString(40, y_pos, "AI Executive Summary")
        
        y_pos -= 20
        
        words = ai_summary.split()
        lines = []
        current_line = ""
        for word in words:
            if len(current_line + word) > 95:
                lines.append(current_line.strip())
                current_line = word + " "
            else:
                current_line += word + " "
        if current_line:
            lines.append(current_line.strip())
            
        box_height = (len(lines) * 16) + 16 
        
        p.setFillColorRGB(0.95, 0.96, 0.98) 
        p.rect(40, y_pos - box_height, width - 80, box_height, fill=1, stroke=0)
        
        p.setFillColorRGB(0.2, 0.4, 0.7) 
        p.rect(40, y_pos - box_height, 4, box_height, fill=1, stroke=0)
        
        p.setFillColorRGB(0.1, 0.1, 0.1)
        textobject = p.beginText(55, y_pos - 18) 
        textobject.setFont("Helvetica", 10)
        textobject.setLeading(16) 
        
        for line in lines:
            textobject.textLine(line)
        p.drawText(textobject)

    # --- 5. Disclaimer Footer ---
    p.setFont("Helvetica-Oblique", 8)
    p.setFillColorRGB(0.6, 0.6, 0.6)
    p.drawCentredString(width / 2, 40, "Note: This estimate relies on predictive machine learning models and spatial proximity math.")
    p.drawCentredString(width / 2, 30, "Results should be used for informational planning purposes only. Generated by ZipCost.")
    
    p.showPage()
    p.save()
    buffer.seek(0)
    return buffer


# ==========================================
# 5. MAIN APPLICATION
# ==========================================
def main():
    # Show welcome lightbox once on initial page visit
    if "welcome_seen" not in st.session_state:
        st.session_state["welcome_seen"] = True
        show_welcome_modal()

    if "zip_input" not in st.session_state:
        st.session_state["zip_input"] = ""

    st.title("🏙️ ZipCost")
    st.markdown("### Non-Mortgage Living Expense Estimator • Harris, Fort Bend, and Galveston Counties")

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODEL_FILENAME = os.path.join(BASE_DIR, "xgboost_cost_model.joblib")
    DB_FILENAME = os.path.join(BASE_DIR, "living_costs.db")

    try:
        model = load_model(MODEL_FILENAME)
        df = load_all_db_data(DB_FILENAME) 
    except Exception as e:
        st.error(f"Critical Initialization Error: {e}")
        st.stop()

    # --- UI SIDEBAR ---
    st.sidebar.header("1. Property Parameters")
    zip_query = st.sidebar.text_input(
        "Enter 5-Digit ZIP Code",
        key="zip_input",
        max_chars=5,
        placeholder="e.g. 77598"
    ).strip()
    sqft_input = st.sidebar.slider("Property Square Footage", min_value=800, max_value=4000, value=1500, step=50)
    occupants_input = st.sidebar.slider("Household Occupants", min_value=1, max_value=6, value=2)

    st.sidebar.markdown("---")
    st.sidebar.header("2. Housing Governance & HOA")
    include_hoa = st.sidebar.toggle("Enable Subdivision / HOA Fees", value=False, help="Toggle on if targeting housing within a managed HOA community.")

    st.sidebar.markdown("---")
    st.sidebar.header("3. Household Budget Profiles")

    tier_display_names = [
        "Thrifty (SNAP Baseline / Maximum Savings)",
        "Low-Cost (Budget-Conscious / Sales & Coupons)",
        "Moderate-Cost (Standard Middle-Class Average)",
        "Liberal (Premium / Specialty & Organic Focus)"
    ]
    selected_tier_name = st.sidebar.selectbox("USDA Grocery Plan Tier", tier_display_names, index=2)
    view_mode = st.sidebar.radio("Display Horizon", ["Monthly ($/mo)", "Annualized ($/yr)"], horizontal=True)
    time_multiplier = 12 if view_mode == "Annualized ($/yr)" else 1
    is_monthly = (time_multiplier == 1)
    horizon_label = "Monthly" if is_monthly else "Annual"

    # --- BLANK / INCOMPLETE ZIP STATE HANDLING ---
    if not zip_query:
        st.sidebar.markdown("---")
        st.sidebar.header("4. ZIP Classification Profile")
        st.sidebar.caption("Enter a 5-digit ZIP code above to view local utility and governance details.")

        st.markdown("---")
        st.info("👈 **Get Started:** Enter a 5-digit ZIP code from **Harris, Fort Bend, or Galveston County** in the sidebar to generate a localized non-mortgage living expense breakdown.")
        st.markdown("#### Quick-Start Sample ZIP Codes")
        s_col1, s_col2, s_col3 = st.columns(3)
        with s_col1:
            st.button(
                "🏙️ 77598 — Webster (Urban Core)",
                on_click=set_sample_zip,
                args=("77598",),
                use_container_width=True
            )
        with s_col2:
            st.button(
                "🏘️ 77494 — Katy (Suburban MUD)",
                on_click=set_sample_zip,
                args=("77494",),
                use_container_width=True
            )
        with s_col3:
            st.button(
                "🌊 77550 — Galveston (Coastal TWIA)",
                on_click=set_sample_zip,
                args=("77550",),
                use_container_width=True
            )
        st.stop()

    if len(zip_query) < 5 or not zip_query.isdigit():
        st.warning("Please enter a valid 5-digit numeric ZIP code (e.g., `77598`, `77494`, or `77550`).")
        st.stop()

    # --- SQL DATABASE LOOKUP PIPELINE ---
    selected_row = query_single_zip(DB_FILENAME, zip_query)
    
    if selected_row.empty:
        st.error(f"❌ ZIP Code '{zip_query}' not found in the regional tri-county dataset.")
        st.stop()
    data = selected_row.iloc[0]

    city_name = data.get('city_name', 'Houston Area')
    county_name = data.get('county_name', 'Unknown')
    archetype = data.get('cluster_archetype_name', 'Unclassified Region')
    pop_growth_pct = float(data.get('five_year_pop_growth_pct', 0.0))

    # Dynamic profile summary tailored to the user's selected ZIP code
    gov_desc = "suburban MUD utility tax governance" if int(data.get('water_mud_flag', 0)) == 1 else "standard municipal utility infrastructure"
    coastal_desc = "within a mandatory TWIA coastal windstorm boundary" if int(data.get('twia_mandatory', 0)) == 1 else "outside coastal TWIA windstorm surcharges"
    flood_val = float(data.get('pct_area_100yr_flood', 0.0))
    profile_note = f"ZIP {zip_query} ({county_name} County) operates under {gov_desc}, sits {coastal_desc}, and has {flood_val:.1f}% 100-year floodplain exposure."

    st.sidebar.markdown("---")
    st.sidebar.header("4. ZIP Classification Profile")
    st.sidebar.markdown(f"""
    <div style="font-size: 14px; line-height: 1.5;">
    <b>ZIP Code:</b> {zip_query}<br>
    <b>City / County:</b> {city_name} ({county_name})<br>
    <b>Archetype:</b> {archetype}<br><br>
    <b>5-Year Population Growth Rate:</b> {pop_growth_pct:+.1f}%<br>
    <i>{profile_note}</i>
    </div>
    """, unsafe_allow_html=True)

    # --- ML DATA PREPARATION ---
    features = {
        'sqft': sqft_input,
        'occupants': occupants_input,
        'pct_area_100yr_flood': float(data.get('pct_area_100yr_flood', 0.0)),
        'twia_mandatory': int(data.get('twia_mandatory', 0)),
        'water_mud_flag': int(data.get('water_mud_flag', 0)),
        'houston_cpi_food_scalar': float(data.get('houston_cpi_food_scalar', 1.0)),
        'effective_tax_rate_pct': float(data.get('effective_tax_rate_pct', 2.2)),
        'five_year_pop_growth_pct': pop_growth_pct
    }

    expected_features = ['sqft', 'occupants', 'pct_area_100yr_flood', 'twia_mandatory',
                         'water_mud_flag', 'houston_cpi_food_scalar', 'effective_tax_rate_pct',
                         'five_year_pop_growth_pct']
    input_df = pd.DataFrame([features])[expected_features]

    # --- PREDICTION EXECUTION ---
    with st.spinner("Running XGBoost Inference..."):
        predictions = model.predict(input_df)[0]

    ml_food = predictions[0]
    ml_elec = predictions[1]
    ml_water = predictions[2]
    ml_gas = predictions[3]
    ml_hoa = predictions[4]

    tier_scalars = {
        "Thrifty (SNAP Baseline / Maximum Savings)": 0.75,
        "Low-Cost (Budget-Conscious / Sales & Coupons)": 0.88,
        "Moderate-Cost (Standard Middle-Class Average)": 1.00,
        "Liberal (Premium / Specialty & Organic Focus)": 1.20
    }
    grocery_multiplier = tier_scalars[selected_tier_name]

    pred_food = (ml_food * grocery_multiplier) * time_multiplier
    pred_utils = (ml_elec + ml_water + ml_gas) * time_multiplier
    pred_hoa = (ml_hoa * time_multiplier) if include_hoa else 0.0
    pred_twia = calculate_twia_surcharge(features['twia_mandatory'], time_multiplier)

    total_cost = pred_food + pred_utils + pred_hoa + pred_twia

    # --- ARBITRAGE EXECUTION ---
    best_alt_data, arbitrage_type = find_nearest_arbitrage_zip(df, data)
    alt_zip = best_alt_data['zip_code']
    alt_city = best_alt_data.get('city_name', 'Nearby')
    dist_miles = calc_geo_distance_miles(data.get('latitude'), data.get('longitude'), best_alt_data.get('latitude'), best_alt_data.get('longitude'))

    is_optimal_target = (alt_zip == zip_query) or (arbitrage_type == "optimal")

    alt_features = features.copy()
    alt_features.update({
        'pct_area_100yr_flood': float(best_alt_data.get('pct_area_100yr_flood', 0.0)),
        'twia_mandatory': int(best_alt_data.get('twia_mandatory', 0)),
        'water_mud_flag': int(best_alt_data.get('water_mud_flag', 0)),
        'houston_cpi_food_scalar': float(best_alt_data.get('houston_cpi_food_scalar', 1.0)),
        'effective_tax_rate_pct': float(best_alt_data.get('effective_tax_rate_pct', features['effective_tax_rate_pct'])),
        'five_year_pop_growth_pct': float(best_alt_data.get('five_year_pop_growth_pct', 0.0))
    })
    alt_df = pd.DataFrame([alt_features])[expected_features]
    alt_preds = model.predict(alt_df)[0]

    alt_pred_food = (alt_preds[0] * grocery_multiplier) * time_multiplier
    alt_pred_utils = (alt_preds[1] + alt_preds[2] + alt_preds[3]) * time_multiplier
    alt_pred_hoa = (alt_preds[4] * time_multiplier) if include_hoa else 0.0
    alt_pred_twia = calculate_twia_surcharge(int(alt_features['twia_mandatory']), time_multiplier)
    
    alt_total_cost = alt_pred_food + alt_pred_utils + alt_pred_hoa + alt_pred_twia

    # --- PDF EXPORT COMPONENT (AI ENHANCED) ---
    st.sidebar.markdown("---")
    st.sidebar.header("5. Export Component")
    if st.sidebar.button("📄 Generate Executive Report PDF"):
        with st.spinner("Generating AI Narrative & Building PDF..."):
            narrative = generate_ai_narrative(
                city_name, total_cost, pred_food, pred_utils, pred_twia, 
                is_optimal_target, alt_zip, alt_city, alt_total_cost, horizon_label=horizon_label
            )
            
            pdf_buffer = generate_pdf_report(
                zip_query, city_name, archetype, pop_growth_pct, 
                total_cost, pred_food, pred_utils, pred_twia, pred_hoa,
                is_optimal_target, alt_zip, alt_city, alt_total_cost, alt_pred_food, alt_pred_utils, alt_pred_twia, alt_pred_hoa,
                ai_summary=narrative, horizon_label=horizon_label
            )
            
            st.sidebar.success("Report Generated Successfully!")
            st.sidebar.download_button(
                label="📥 Download PDF",
                data=pdf_buffer,
                file_name=f"ZipCost_Expense_Report_{zip_query}.pdf",
                mime="application/pdf",
                use_container_width=True
            )

    # --- RENDER DASHBOARD HEADER ---
    if features['twia_mandatory'] == 1:
        st.warning(f"🌊 **Coastal Zone Designation ({city_name}):** Located within TWIA coastal policy eligibility boundary.")
    if features['pct_area_100yr_flood'] > 20.0:
        st.error(f"⚠️ **High Flood Hazard Alert ({city_name}):** {features['pct_area_100yr_flood']:.1f}% of this ZIP area lies within the 100-year floodplain.")

    st.subheader(f"Cost Breakdown for ZIP Code: {zip_query} | {city_name} ({archetype})")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Total Occupancy Cost", f"${total_cost:,.2f}")
    with col2:
        st.metric(f"Food ({selected_tier_name.split(' ')[0]})", f"${pred_food:,.2f}")
    with col3:
        st.metric("Utilities", f"${pred_utils:,.2f}")
    with col4:
        st.metric("TWIA Surcharge", f"${pred_twia:,.2f}" if features['twia_mandatory'] == 1 else "$0.00")
    with col5:
        st.metric("5-Yr Pop Growth", f"{pop_growth_pct:+.1f}%")

    st.markdown("---")

    # --- DEEP DIVE TABS ---
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "💰 Itemized Breakdown & Comparison",
        "🌊 Flood & MUD Risk",
        "⚡ Utility Grid Detail",
        "🎯 Budget Recommender",
        "🧠 AI Architecture & Framework"
    ])

    with tab1:
        st.subheader(f"Target vs. Alternative Component Comparison — ZIP {zip_query} ({city_name})")
        if is_optimal_target:
            st.success(f"🌟 **Optimal Non-Mortgage Governance:** ZIP {zip_query} already operates on optimal municipal utilities without MUD taxes or coastal surcharges. No alternative migration required.")
            comp_rows = ["Groceries & Food", "Utilities (Power/Water/Gas)"]
            target_vals = [f"${pred_food:,.2f}", f"${pred_utils:,.2f}"]
            if features['twia_mandatory'] == 1:
                comp_rows.append("Mandatory TWIA Coastal Surcharge")
                target_vals.append(f"${pred_twia:,.2f}")
            if include_hoa:
                comp_rows.append("Optional Subdivision Dues / HOA")
                target_vals.append(f"${pred_hoa:,.2f}")
            comp_rows.extend(["Total Estimated Cost", "5-Year Pop Growth Rate", "100-Yr Flood Exposure", "MUD Governance"])
            target_vals.extend([f"${total_cost:,.2f}", f"{pop_growth_pct:+.1f}%", f"{features['pct_area_100yr_flood']:.1f}%", "Suburban MUD" if features['water_mud_flag']==1 else "Standard Municipal"])

            comp_df = pd.DataFrame({
                "Cost / Metric": comp_rows,
                f"Target & Optimal: {zip_query} ({city_name})": target_vals
            })
            st.table(comp_df)
        else:
            st.info(f"💡 **Arbitrage Found:** Evaluating nearby **ZIP {alt_zip} ({alt_city})** — ~{dist_miles:.1f} miles away (straight-line). Total Cost: ${alt_total_cost:,.2f}")
            comp_rows = ["Groceries & Food", "Utilities (Power/Water/Gas)"]
            target_vals = [f"${pred_food:,.2f}", f"${pred_utils:,.2f}"]
            alt_vals = [f"${alt_pred_food:,.2f}", f"${alt_pred_utils:,.2f}"]

            if features['twia_mandatory'] == 1 or alt_features['twia_mandatory'] == 1:
                comp_rows.append("Mandatory TWIA Coastal Surcharge")
                target_vals.append(f"${pred_twia:,.2f}")
                alt_vals.append(f"${alt_pred_twia:,.2f}")

            if include_hoa:
                comp_rows.append("Optional Subdivision Dues / HOA")
                target_vals.append(f"${pred_hoa:,.2f}")
                alt_vals.append(f"${alt_pred_hoa:,.2f}")

            comp_rows.extend(["Total Estimated Cost", "5-Year Pop Growth Rate", "100-Yr Flood Exposure", "MUD Governance"])
            target_vals.extend([f"${total_cost:,.2f}", f"{pop_growth_pct:+.1f}%", f"{features['pct_area_100yr_flood']:.1f}%", "Suburban MUD" if features['water_mud_flag']==1 else "Standard Municipal"])
            alt_vals.extend([f"${alt_total_cost:,.2f}", f"{float(best_alt_data.get('five_year_pop_growth_pct', 0.0)):+.1f}%", f"{alt_features['pct_area_100yr_flood']:.1f}%", "Suburban MUD" if alt_features['water_mud_flag']==1 else "Standard Municipal"])

            comp_df = pd.DataFrame({
                "Cost / Metric": comp_rows,
                f"Target: {zip_query} ({city_name})": target_vals,
                f"Alternative: {alt_zip} ({alt_city})": alt_vals
            })
            st.table(comp_df)
    
        # --- 5-YEAR COST & ARBITRAGE PROJECTION ENGINE ---
        import altair as alt

        st.divider()
        st.subheader(f"📈 5-Year Non-Mortgage Expense Projection — ZIP {zip_query} ({city_name})")
        st.caption(
            f"Projects how your estimated non-mortgage living costs for ZIP {zip_query} ({city_name}) could grow over the next 5 years "
            "based on regional food inflation, local utility demand, and coastal windstorm trends."
        )

        scenario = st.selectbox(
            "Select Cost Growth Scenario",
            [
                "Baseline Tri-County Forecast (3.2% Food | 3.8% Utils | 7.5% Coastal Ins.)",
                "Conservative Low-Inflation (2.5% Food | 3.0% Utils | 4.5% Coastal Ins.)",
                "High-Inflation & Coastal Stress Test (4.5% Food | 5.5% Utils | 11.0% Coastal Ins.)"
            ],
            index=0
        )

        if "Conservative" in scenario:
            r_food, r_utils, r_twia, r_hoa = 0.025, 0.030, 0.045, 0.025
        elif "Stress Test" in scenario:
            r_food, r_utils, r_twia, r_hoa = 0.045, 0.055, 0.110, 0.050
        else:
            r_food, r_utils, r_twia, r_hoa = 0.032, 0.038, 0.075, 0.035

        # Modulate utility growth slightly by local 5-year population growth (capped at +1.5%)
        pop_demand_adj = min(max(pop_growth_pct, 0.0) * 0.0002, 0.015)
        r_utils_target = r_utils + pop_demand_adj

        unit_suffix = "/mo" if is_monthly else "/yr"
        y_step = 100 if is_monthly else 1000

        base_food = float(pred_food)
        base_utils = float(pred_utils)
        base_twia = float(pred_twia)
        base_hoa = float(pred_hoa)

        years = [f"Year {y}" for y in range(1, 6)]
        target_series = []
        for y in range(5):
            yr_cost = (
                base_food * ((1 + r_food) ** y)
                + base_utils * ((1 + r_utils_target) ** y)
                + base_twia * ((1 + r_twia) ** y)
                + base_hoa * ((1 + r_hoa) ** y)
            )
            target_series.append(round(float(yr_cost), 2))

        target_col = f"Target {zip_query} ({city_name})".replace(":", "")
        pct_change = ((target_series[-1] / target_series[0]) - 1) * 100 if target_series[0] > 0 else 0.0

        # Row 1: Target ZIP Year 1 vs. Year 5 Cost
        p_col1, p_col2 = st.columns(2)
        with p_col1:
            st.metric(
                f"Target ({zip_query}) Year 1 {horizon_label} Cost",
                f"${target_series[0]:,.2f}{unit_suffix}"
            )
        with p_col2:
            st.metric(
                f"Target ({zip_query}) Year 5 Projected {horizon_label} Cost",
                f"${target_series[-1]:,.2f}{unit_suffix}",
                delta=f"+${target_series[-1] - target_series[0]:,.2f}{unit_suffix} (+{pct_change:.1f}%)",
                delta_color="inverse"
            )

        if is_optimal_target:
            proj_df = pd.DataFrame({
                "Year": years,
                target_col: target_series
            })
            all_vals = target_series
        else:
            alt_pop_growth = float(best_alt_data.get('five_year_pop_growth_pct', 0.0))
            r_utils_alt = r_utils + min(max(alt_pop_growth, 0.0) * 0.0002, 0.015)

            alt_base_food = float(alt_pred_food)
            alt_base_utils = float(alt_pred_utils)
            alt_base_twia = float(alt_pred_twia)
            alt_base_hoa = float(alt_pred_hoa)

            alt_series = []
            for y in range(5):
                yr_alt = (
                    alt_base_food * ((1 + r_food) ** y)
                    + alt_base_utils * ((1 + r_utils_alt) ** y)
                    + alt_base_twia * ((1 + r_twia) ** y)
                    + alt_base_hoa * ((1 + r_hoa) ** y)
                )
                alt_series.append(round(float(yr_alt), 2))

            alt_col = f"Alternative {alt_zip} ({alt_city})".replace(":", "")
            alt_pct_change = ((alt_series[-1] / alt_series[0]) - 1) * 100 if alt_series[0] > 0 else 0.0
            yr1_gap = target_series[0] - alt_series[0]
            yr5_gap = target_series[-1] - alt_series[-1]

            # Row 2: Identical Year 1 vs. Year 5 Cost layout for the Alternative ZIP
            a_col1, a_col2 = st.columns(2)
            with a_col1:
                st.metric(
                    f"Alternative ({alt_zip}) Year 1 {horizon_label} Cost",
                    f"${alt_series[0]:,.2f}{unit_suffix}"
                )
            with a_col2:
                st.metric(
                    f"Alternative ({alt_zip}) Year 5 Projected {horizon_label} Cost",
                    f"${alt_series[-1]:,.2f}{unit_suffix}",
                    delta=f"+${alt_series[-1] - alt_series[0]:,.2f}{unit_suffix} (+{alt_pct_change:.1f}%)",
                    delta_color="inverse"
                )

            # Monthly (or Annual) Savings displayed cleanly underneath both cost rows
            st.success(
                f"💰 **Estimated {horizon_label} Savings ({zip_query} vs. {alt_zip}):** "
                f"Year 1: **${yr1_gap:,.2f}{unit_suffix}**  |  "
                f"Year 5 Projected: **${yr5_gap:,.2f}{unit_suffix}**"
            )

            proj_df = pd.DataFrame({
                "Year": years,
                target_col: target_series,
                alt_col: alt_series
            })
            all_vals = target_series + alt_series

        # Build zoomed Altair line chart with exact $100 (monthly) or $1,000 (annual) y-axis increments
        y_min = math.floor(min(all_vals) / y_step) * y_step
        y_max = math.ceil(max(all_vals) / y_step) * y_step
        if y_max <= y_min:
            y_max = y_min + y_step
        tick_values = list(range(int(y_min), int(y_max) + y_step, y_step))

        proj_long = proj_df.melt(id_vars=["Year"], var_name="Location", value_name="Cost")
        proj_chart = (
            alt.Chart(proj_long)
            .mark_line(point=alt.OverlayMarkDef(size=75), strokeWidth=3)
            .encode(
                x=alt.X("Year:N", title="Projection Timeline", axis=alt.Axis(labelAngle=0)),
                y=alt.Y(
                    "Cost:Q",
                    title=f"Estimated {horizon_label} Cost ($)",
                    scale=alt.Scale(domain=[y_min, y_max], zero=False),
                    axis=alt.Axis(values=tick_values, format="$,.0f")
                ),
                color=alt.Color("Location:N", legend=alt.Legend(orient="bottom", title=None)),
                tooltip=[
                    alt.Tooltip("Year:N", title="Timeline"),
                    alt.Tooltip("Location:N", title="Area"),
                    alt.Tooltip("Cost:Q", title=f"{horizon_label} Cost", format="$,.2f")
                ]
            )
            .properties(height=340)
        )
        st.altair_chart(proj_chart, use_container_width=True)

        if is_optimal_target:
            table_df = pd.DataFrame({
                "Projection Year": years,
                f"Target ({zip_query} - {city_name}) {horizon_label}": [f"${v:,.2f}{unit_suffix}" for v in target_series]
            })
        else:
            table_df = pd.DataFrame({
                "Projection Year": years,
                f"Target ({zip_query} - {city_name}) {horizon_label}": [f"${v:,.2f}{unit_suffix}" for v in target_series],
                f"Alternative ({alt_zip} - {alt_city}) {horizon_label}": [f"${v:,.2f}{unit_suffix}" for v in alt_series],
                f"Projected {horizon_label} Savings": [f"${t - a:,.2f}{unit_suffix}" for t, a in zip(target_series, alt_series)]
            })
        st.dataframe(table_df, use_container_width=True, hide_index=True)

        # --- TRANSPARENCY & METHODOLOGY DISCLOSURE (PLAIN ENGLISH) ---
        with st.expander("ℹ️ How We Calculate These Numbers (Transparency Guide)"):
            st.markdown(f"""
            #### Two-Step Forecast Approach
            Our machine learning model was trained on current housing and utility data across 279 ZIP codes in Harris, Fort Bend, and Galveston counties—not historical multi-year inflation data. To give you a realistic 5-year outlook without guessing beyond what the model learned, we break the calculation into two parts:
            * **Year 1 (Today's Baseline):** Calculated directly by our AI model using your home size (`{sqft_input:,} sqft`), household size (`{occupants_input}`), and local ZIP `{zip_query}` rules.
            * **Years 2–5 (Annual Cost Growth):** Applies realistic yearly inflation rates to each non-mortgage expense category based on Greater Houston and coastal Texas benchmarks.

            #### Local Population Growth Adjustment (`{zip_query}`)
            Fast-growing neighborhoods have to build new water lines, substations, and power grid capacity, which pushes utility bills up slightly faster over time.
            * **How it works:** We add a small **+0.02%** utility adjustment for every **1%** of 5-year population growth in your ZIP code (capped at **+1.50%** max).
            * **Your ZIP (`{zip_query}`):** Population growth is `{pop_growth_pct:+.1f}%`, which adds **`+{pop_demand_adj*100:.2f}%`** to the base utility rate (`{r_utils*100:.1f}%`), giving an adjusted utility growth rate of **`{r_utils_target*100:.2f}% per year`**.
            """)

            assumptions_df = pd.DataFrame({
                "Expense Category": [
                    "Groceries & Food",
                    "Utilities (Power, Water, Gas)",
                    "Coastal Windstorm Insurance (TWIA)",
                    "HOA / Subdivision Dues (Non-Mortgage)"
                ],
                "Conservative": ["2.5% / yr", "3.0% / yr", "4.5% / yr", "2.5% / yr"],
                "Baseline (Default)": ["3.2% / yr", "3.8% / yr", "7.5% / yr", "3.5% / yr"],
                "Stress Test": ["4.5% / yr", "5.5% / yr", "11.0% / yr", "5.0% / yr"],
                "Where These Rates Come From": [
                    "U.S. Bureau of Labor Statistics (BLS) Houston grocery price trends & USDA food plans (~2.5% historical average; 3.2% accounts for recent supply-chain price swings).",
                    "BLS Houston energy inflation data, Texas residential electricity rates (EIA), and local grid upgrade fees (CenterPoint / TNMP).",
                    "Texas Dept. of Insurance (TDI) filings for coastal catastrophe zones (Galveston & eastern Harris County). Texas law caps standard TWIA rate hikes at 10% per year (15% after major storms), so 7.5% reflects a middle-ground increase.",
                    "BLS Houston household operations trends covering common-area landscaping, community pools/parks, street lighting, and neighborhood management fees."
                ]
            })
            st.table(assumptions_df)
            st.caption(
                "**Note:** Year 1 is based on current local data, while Years 2–5 are planning estimates designed to help you compare how non-mortgage costs grow across different ZIP codes rather than guaranteed future prices."
            )
    
    with tab2:
        st.subheader(f"Actuarial Flood Hazard & Municipal Water Governance — ZIP {zip_query} ({city_name})")
        st.markdown("""
        This tab evaluates structural flood exposure and water service governance for the selected ZIP code. 
        It details historical National Flood Insurance Program (NFIP) claim payouts, 100-year floodplain area percentages, 
        and Municipal Utility District (MUD) unincorporated tax governance rules to assess long-term infrastructure reliability.
        """)
        st.markdown("---")
        
        f_col1, f_col2, f_col3 = st.columns(3)
        with f_col1:
            st.metric("100-Yr Flood Zone Area", f"{float(data.get('pct_area_100yr_flood', 0.0)):.1f}%")
        with f_col2:
            st.metric("Water Base Monthly Fee", f"${float(data.get('water_base_monthly_fee', 0.0)):,.2f}")
        with f_col3:
            st.metric("Water Rate per 1k Gal", f"${float(data.get('water_rate_per_1k_gal', 0.0)):,.2f}")

        st.markdown("---")
        st.subheader("Historical FEMA Flood Claims & Payouts")
        st.markdown("""
        The following metrics reflect historical data from the National Flood Insurance Program (NFIP). This data helps quantify the actual severity and frequency of past flood events in this ZIP code:
        * **Historical NFIP Flood Claims:** The total volume of approved flood damage claims. A higher count indicates recurring neighborhood flooding.
        * **Average Building Payout:** The average compensation paid for structural repairs (e.g., walls, foundations, electrical). Higher dollar amounts point to deeper, more destructive floodwaters.
        * **Average Contents Payout:** The average compensation paid for lost personal property (e.g., furniture, appliances, clothing) inside the home.
        """)
        
        st.markdown(f"**Historical NFIP Flood Claims:** {data.get('nfip_total_claims', 'N/A')}")
        st.markdown(f"**Average Building Payout:** ${float(data.get('nfip_avg_building_claim', 0.0)):,.2f}")
        st.markdown(f"**Average Contents Payout:** ${float(data.get('nfip_avg_contents_claim', 0.0)):,.2f}")
        st.markdown("---")
        if features['water_mud_flag'] == 1:
            st.warning("⚠️ **Suburban MUD Territory Notice:** This ZIP code is predominantly located in unincorporated territory served by Suburban Municipal Utility Districts (MUDs), resulting in additional property tax levies.")
        else:
            st.success("✅ **Standard Municipal Jurisdiction:** Serviced directly by municipal infrastructure. No additional MUD property tax levies apply.")

    with tab3:
        st.subheader(f"Utility Delivery Grid Operators — ZIP {zip_query} ({city_name})")
        g_col1, g_col2 = st.columns(2)
        with g_col1:
            st.markdown(f"### ⚡ Electricity")
            st.markdown(f"- **Transmission & Delivery Utility:** `{data.get('elec_provider', 'Unknown TDU')}`")
            st.markdown(f"- **Base Monthly Fee:** `${float(data.get('elec_base_monthly_fee', 0.0)):.2f}`")
            st.markdown(f"- **Delivery Surcharge per kWh:** `${float(data.get('elec_delivery_rate_per_kwh', 0.0)):.4f}`")
        with g_col2:
            st.markdown(f"### 🔥 Natural Gas")
            st.markdown(f"- **Gas Utility Distribution Provider:** `{data.get('gas_provider', 'Unknown TDU')}`")
            st.markdown(f"- **Base Monthly Fee:** `${float(data.get('gas_base_monthly_fee', 0.0)):.2f}`")
            st.markdown(f"- **Distribution Charge per CCF:** `${float(data.get('gas_distribution_rate_per_ccf', 0.0)):.4f}`")

    with tab4:
        st.subheader("Regional Budget Recommender")
        st.markdown(f"Find alternative ZIP codes within a specific radius of **{zip_query} ({city_name})** that fit your maximum occupancy budget.")
        
        default_budget = 1500.0 if is_monthly else 18000.0
        max_cap = 10000.0 if is_monthly else 120000.0
        step_val = 100.0 if is_monthly else 1000.0

        with st.form("budget_recommender_form"):
            r_col1, r_col2 = st.columns(2)
            with r_col1:
                max_budget = st.number_input(f"Maximum {horizon_label} Budget ($)", min_value=500.0, max_value=max_cap, value=default_budget, step=step_val)
            with r_col2:
                search_radius = st.slider("Search Radius (Miles)", min_value=1, max_value=50, value=10)
                
            submit_search = st.form_submit_button("Search Affordable Areas")

        if submit_search:
            with st.spinner("Scanning regional ZIP codes..."):
                target_lat = data.get('latitude', 0.0)
                target_lon = data.get('longitude', 0.0)
                df_search = df.copy()
                df_search['dist_to_target'] = df_search.apply(
                    lambda r: calc_geo_distance_miles(target_lat, target_lon, r.get('latitude', 0.0), r.get('longitude', 0.0)), axis=1
                )
                nearby_df = df_search[(df_search['dist_to_target'] <= search_radius) & (df_search['zip_code'] != zip_query)].copy()

                if nearby_df.empty:
                    st.warning(f"No alternative ZIP codes found within {search_radius} miles of {zip_query}.")
                else:
                    batch_input = pd.DataFrame({
                        'sqft': sqft_input,
                        'occupants': occupants_input,
                        'pct_area_100yr_flood': nearby_df['pct_area_100yr_flood'].fillna(0.0),
                        'twia_mandatory': nearby_df['twia_mandatory'].fillna(0),
                        'water_mud_flag': nearby_df['water_mud_flag'].fillna(0),
                        'houston_cpi_food_scalar': nearby_df['houston_cpi_food_scalar'].fillna(1.0),
                        'effective_tax_rate_pct': nearby_df['effective_tax_rate_pct'].fillna(2.2),
                        'five_year_pop_growth_pct': nearby_df['five_year_pop_growth_pct'].fillna(0.0)
                    })

                    batch_preds = model.predict(batch_input[expected_features])
                    
                    food_costs = (batch_preds[:, 0] * grocery_multiplier) * time_multiplier
                    utils_costs = (batch_preds[:, 1] + batch_preds[:, 2] + batch_preds[:, 3]) * time_multiplier
                    hoa_costs = (batch_preds[:, 4] * time_multiplier) if include_hoa else 0.0
                    twia_costs = batch_input['twia_mandatory'].apply(lambda x: calculate_twia_surcharge(int(x), time_multiplier))

                    nearby_df['Estimated Total'] = food_costs + utils_costs + hoa_costs + twia_costs
                    
                    affordable_df = nearby_df[nearby_df['Estimated Total'] <= max_budget]
                    
                    if affordable_df.empty:
                        st.error(f"No ZIP codes within {search_radius} miles met the {horizon_label.lower()} budget of ${max_budget:,.2f}.")
                    else:
                        st.success(f"Found {len(affordable_df)} affordable ZIP codes within {search_radius} miles of {zip_query}!")
                        display_cols = ['zip_code', 'city_name', 'cluster_archetype_name', 'dist_to_target', 'Estimated Total']
                        cost_col_name = f"Total {horizon_label} Cost"
                        res_df = affordable_df[display_cols].sort_values('Estimated Total').rename(columns={
                            'zip_code': 'ZIP',
                            'city_name': 'City',
                            'cluster_archetype_name': 'Archetype',
                            'dist_to_target': 'Straight-Line Distance (mi)',
                            'Estimated Total': cost_col_name
                        })
                        
                        res_df[cost_col_name] = res_df[cost_col_name].apply(lambda x: f"${x:,.2f}")
                        res_df['Straight-Line Distance (mi)'] = res_df['Straight-Line Distance (mi)'].apply(lambda x: f"{x:.1f}")
                        st.dataframe(res_df, use_container_width=True, hide_index=True)

    with tab5:
        st.header("🧠 AI Architecture & Framework")
        st.markdown("""
        **ZipCost** combines non-linear Machine Learning, Explainable AI (XAI), Spatial Proximity Analytics, 
        and Generative AI summarization to deliver precise, audit-defensible non-mortgage living cost predictions across Harris, Fort Bend, and Galveston Counties.
        """)
        st.divider()

        # Section 1: Multi-Target ML Predictive Engine
        st.markdown("### 1. Multi-Target Machine Learning (Predictive Engine)")
        col_ai1, col_ai2 = st.columns([1, 2])
        with col_ai1:
            st.info("""
            **Technology Used:**  
            XGBoost (`MultiOutputRegressor`)  
            
            **Where It Operates:**  
            Backend Model Pipeline (`xgboost_cost_model.joblib`)
            """)
        with col_ai2:
            st.markdown("""
            * **How It Works:** Rather than relying on simple linear averages or static lookup tables, our core engine runs an ensemble of gradient-boosted decision trees. When a user adjusts sidebar parameters (ZIP code, square footage, household occupants), the model simultaneously predicts all **five core non-mortgage expense targets** (Food, Electricity, Water, Natural Gas, and HOA) in real time.
            * **Why XGBoost:** Regional living costs exhibit sudden "step-function" price jumps across administrative borders (such as Municipal Utility District water tax levies or coastal windstorm zones). Gradient-boosted trees excel at capturing these complex non-linear spatial boundaries with high accuracy.
            """)
        st.divider()

        # Section 2: Explainable AI (XAI)
        st.markdown("### 2. Explainable AI & Model Interpretability (XAI)")
        col_xai1, col_xai2 = st.columns([1, 2])
        with col_xai1:
            st.success("""
            **Technology Used:**  
            SHAP (SHapley Additive exPlanations)  
            
            **Where It Operates:**  
            Model Training & Feature Importance Pipeline
            """)
        with col_xai2:
            st.markdown("""
            * **How It Works:** Machine learning models can act as opaque "black boxes." We integrate SHAP, grounded in cooperative game theory, to calculate the exact contribution of each input variable.
            * **Why It Matters:** SHAP quantifies precisely how much each feature (e.g., adding an occupant vs. increasing home square footage) pushes each predicted cost above or below the baseline regional intercept, providing full transparency and auditability.
            """)
        st.divider()

        # Section 3: Spatial Distance Analytics (Arbitrage Engine)
        st.markdown("### 3. Spatial Distance Analytics & Arbitrage Engine")
        col_geo1, col_geo2 = st.columns([1, 2])
        with col_geo1:
            st.warning("""
            **Technology Used:**  
            Spatial Proximity Engine (Haversine Distance Math)  
            
            **Where It Operates:**  
            `💰 Itemized Breakdown & Comparison` & `🎯 Budget Recommender` Tabs
            """)
        with col_geo2:
            st.markdown("""
            * **How It Works:** The engine calculates Great-Circle geographic distances between ZIP code centroids across the tri-county region.
            * **What It Accomplishes:** When a target ZIP code contains heavy financial surcharges (like coastal insurance or MUD property tax levies), the spatial engine scans neighboring locations within a set radius, re-evaluating the XGBoost model to find lower-cost alternative ZIP codes just miles away.
            """)
        st.divider()

        # Section 4: Generative AI Executive Summarization (OpenAI API)
        st.markdown("### 4. Generative AI Executive Summarization (OpenAI API)")
        col_llm1, col_llm2 = st.columns([1, 2])
        with col_llm1:
            st.info("""
            **Technology Used:**  
            OpenAI API (`gpt-4o-mini`) + ReportLab  
            
            **Where It Operates:**  
            Sidebar `5. Export Component` (`generate_ai_narrative()`)
            """)
        with col_llm2:
            st.markdown("""
            * **How It Works:** When a user generates a downloadable executive PDF report, the application passes the verified XGBoost cost breakdown, TWIA coastal status, and spatial arbitrage savings to OpenAI's `gpt-4o-mini` endpoint (`temperature=0.5`, `max_tokens=150`) to synthesize a tailored 3-sentence financial briefing.
            * **Hallucination Guardrails & Separation of Concerns:** The LLM performs **zero financial calculations**. All dollar figures are computed deterministically by XGBoost, SQLite, and TWIA rules first, and the LLM is strictly constrained to translating those pre-verified outputs into plain-English executive commentary—with automatic fallback handling if API credentials are unavailable.
            """)
        st.divider()

        # Section 5: Deterministic Hybrid Rules
        st.markdown("### 5. Hybrid Deterministic & Regulatory Rules")
        st.markdown("""
        To maintain absolute financial defensibility, predictive Machine Learning is paired with deterministic regulatory rules:
        * **Coastal Windstorm Surcharges (TWIA):** Calculated deterministically ($125/mo policy surcharge) directly from Texas Department of Insurance (TDI) eligibility boundaries.
        * **USDA Grocery Tiers:** Scaled using official USDA economy-of-scale formulas based on the selected household budget profile (Thrifty, Low-Cost, Moderate, Liberal).
        """)


if __name__ == "__main__":
    main()
