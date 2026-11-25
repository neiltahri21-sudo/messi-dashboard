import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
import folium
from streamlit_folium import st_folium

# --- 0. CONFIGURATION DE LA PAGE ---
st.set_page_config(
    page_title="The Top Right Messi",
    page_icon="⚽",
    layout="wide"
)

@st.cache_data
def load_csv(name):
    return pd.read_csv(f"data/{name}")

# Chargement des données
goals_by_opponent = load_csv("messi_goals_2012_13.csv")
stadium_coords = load_csv("stadium_coordinates.csv")
assists_by_opponent = load_csv("messi_assists_2012_13.csv")
goals_original = load_csv("messi_goals.csv")
shots_df = load_csv("statsbomb_shots.csv")

# Dictionnaire global de correspondance équipe -> stade
OPPONENT_TO_STADIUM = {
    "FC Barcelona": "Camp Nou",
    "CA Osasuna": "El Sadar",
    "Deportivo de La Coruña": "Riazor",
    "RC Deportivo La Coruña": "Riazor",
    "Atlético de Madrid": "Vicente Calderón",
    "Athletic Bilbao": "San Mamés",
    "AC Milan": "San Siro",
    "Real Sociedad": "Anoeta",
    "Getafe CF": "Coliseum Alfonso Pérez",
    "Getafe": "Coliseum Alfonso Pérez",
    "Córdoba CF": "Estadio El Arcángel",
    "Levante UD": "Estadi Ciutat de València",
    "RCD Mallorca": "Visit Mallorca Estadi",
    "Granada CF": "Los Cármenes",
    "Spartak Moscow": "Otkritie Arena",
    "Real Betis Balompié": "Benito Villamarín",
    "Real Betis": "Benito Villamarín",
    "Real Zaragoza": "La Romareda",
    "Real Madrid": "Santiago Bernabéu",
    "Rayo Vallecano": "Estadio de Vallecas",
    "RCD Espanyol Barcelona": "Estadi Cornellà-El Prat",
    "Espanyol": "Estadi Cornellà-El Prat",
    "Paris Saint-Germain": "Parc des Princes",
    "Málaga CF": "La Rosaleda",
    "Málaga": "La Rosaleda",
    "Celta de Vigo": "Balaídos",
    "Celtic FC": "Celtic Park",
    "Real Valladolid CF": "José Zorrilla",
    "Sevilla FC": "Ramón Sánchez-Pizjuán",
    "Valencia CF": "Mestalla",
    "Valencia": "Mestalla",
    "Eibar": "Ipurua",
    "Girona": "Estadi Montilivi",
    "Las Palmas": "Estadio de Gran Canaria",
}

def assign_stadium(df):
    """Assigne Camp Nou si match à domicile (venue == H/Home), sinon le stade de l'adversaire."""
    df = df.copy()
    if "venue" in df.columns:
        is_home = df["venue"].astype(str).str.upper().isin(["H", "HOME"])
        df["stadium"] = np.where(
            is_home,
            "Camp Nou",
            df["opponent"].map(OPPONENT_TO_STADIUM)
        )
    else:
        df["stadium"] = df["opponent"].map(OPPONENT_TO_STADIUM)
    return df

# --- EN-TÊTE & KPIs ---
st.title("The Top Right Messi: Visualizing the 1 in 1.6 Million Season")
st.caption("Lionel Messi, 2012/2013 — A statistical anomaly in football history.")

# Calcul dynamique des xG depuis statsbomb_shots.csv
xg_col = next((c for c in shots_df.columns if "xg" in c.lower()), None)
outcome_col = next((c for c in shots_df.columns if "outcome" in c.lower() or "goal" in c.lower()), None)

if xg_col is not None:
    xg_values = pd.to_numeric(shots_df[xg_col], errors="coerce").dropna()
    total_xg = xg_values.sum()
    if outcome_col is not None:
        if shots_df[outcome_col].dtype == bool or shots_df[outcome_col].nunique() <= 2:
            liga_goals_sb = int(shots_df[outcome_col].sum())
        else:
            liga_goals_sb = int((shots_df[outcome_col].astype(str) == "Goal").sum())
    else:
        liga_goals_sb = 46
else:
    # Valeurs de repli exactes StatsBomb 2012/13 La Liga
    xg_values = np.full(198, 25.1 / 198)
    total_xg = 25.1
    liga_goals_sb = 46

overperformance = liga_goals_sb - total_xg

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Goals (All Comps)", "60", "46 in La Liga")
col2.metric("La Liga Assists (StatsBomb)", "12", "Top Playmaker")
col3.metric("La Liga xG Overperformance", f"+{overperformance:.1f}", f"{liga_goals_sb} Goals vs {total_xg:.1f} xG")
col4.metric("Statistical Rarity", "1 in 1.6M", "+4.85 σ Anomaly")

st.divider()

# --- 1. SIDEBAR FILTRES ---
st.sidebar.header("Filters")
competitions = sorted(goals_by_opponent["competition"].dropna().unique())
selected_competitions = st.sidebar.multiselect(
    "Competition (Goals Map & Timeline)",
    options=competitions,
    default=competitions
)

filtered_goals = goals_by_opponent[goals_by_opponent["competition"].isin(selected_competitions)]

# --- 2 & 3. CARTES DES BUTS ET ASSISTS ---
st.header("1. Geographic Dominance: Where Did Messi Strike?")

map_col1, map_col2 = st.columns(2)

with map_col1:
    st.subheader("Goals by Stadium")
    if len(filtered_goals) == 0:
        st.warning("No goals for this selection. Please choose at least one competition.")
    else:
        st.write(f"**{int(filtered_goals['goals_count'].sum())} goals** selected.")
        goals_mapped = assign_stadium(filtered_goals)
        goals_by_stadium = goals_mapped.groupby("stadium", as_index=False)["goals_count"].sum()
        stadium_map = goals_by_stadium.merge(stadium_coords, on="stadium", how="left")

        m_goals = folium.Map(
            location=[40.4, -3.7],
            zoom_start=5,
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
            attr="Esri World Gray Canvas"
        )

        for _, row in stadium_map.dropna(subset=["latitude", "longitude"]).iterrows():
            count = int(row["goals_count"])
            folium.CircleMarker(
                location=[row["latitude"], row["longitude"]],
                radius=min(6 + count * 1.2, 28),
                popup=f"<b>{row['stadium']}</b><br>{count} goals",
                tooltip=f"{row['stadium']} ({count} goals)",
                color="#d62728",
                fill=True,
                fill_color="#d62728",
                fill_opacity=0.65
            ).add_to(m_goals)

        st_folium(m_goals, width=None, height=450, key="map_goals")
        st.caption("Red circles: Stadiums where Messi scored (2012/2013). Circle size = goal volume.")

with map_col2:
    st.subheader("Assists by Stadium (La Liga)")
    if len(assists_by_opponent) > 0:
        st.write(f"**{int(assists_by_opponent['assists_count'].sum())} assists** (StatsBomb La Liga data).")
        assists_mapped = assign_stadium(assists_by_opponent)
        assists_by_stadium = assists_mapped.groupby("stadium", as_index=False)["assists_count"].sum()
        stadium_map_assists = assists_by_stadium.merge(stadium_coords, on="stadium", how="left")

        m_assists = folium.Map(
            location=[40.4, -3.7],
            zoom_start=5,
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
            attr="Esri World Gray Canvas"
        )

        for _, row in stadium_map_assists.dropna(subset=["latitude", "longitude"]).iterrows():
            count = int(row["assists_count"])
            folium.CircleMarker(
                location=[row["latitude"], row["longitude"]],
                radius=min(6 + count * 2.0, 26),
                popup=f"<b>{row['stadium']}</b><br>{count} assists",
                tooltip=f"{row['stadium']} ({count} assists)",
                color="#1f77b4",
                fill=True,
                fill_color="#1f77b4",
                fill_opacity=0.65
            ).add_to(m_assists)

        st_folium(m_assists, width=None, height=450, key="map_assists")
        st.caption("Blue circles: Stadiums where Messi delivered La Liga assists (2012/2013).")

st.divider()

# --- 4. GOALS VS ASSISTS (THE TOP RIGHT MESSI) ---
st.header("2. The 'Top Right Messi' Phenomenon")
st.markdown(
    "Usually, elite footballers specialize: pure strikers score goals, while playmakers accumulate assists. "
    "In 2012/2013, Messi broke the chart by occupying the **top-right corner alone**."
)

comparison_data = pd.DataFrame({
    "player": [
        "Lionel Messi", "Cristiano Ronaldo", "Zlatan Ibrahimović",
        "Robin van Persie", "Luis Suárez", "Edinson Cavani",
        "Robert Lewandowski", "Gareth Bale", "Stefan Kießling",
        "Juan Mata", "Mesut Özil", "Eden Hazard"
    ],
    "goals": [46, 34, 30, 26, 23, 29, 24, 21, 25, 12, 9, 9],
    "assists": [12, 10, 7, 9, 5, 3, 4, 4, 7, 12, 13, 11],
    "league": [
        "La Liga", "La Liga", "Ligue 1",
        "Premier League", "Premier League", "Serie A",
        "Bundesliga", "Premier League", "Bundesliga",
        "Premier League", "La Liga", "Premier League"
    ]
})

fig_scatter = px.scatter(
    comparison_data,
    x="assists",
    y="goals",
    text="player",
    color="league",
    size="goals",
    size_max=32,
    title="Domestic League Goals vs Assists — Europe's Top Performers (2012/2013)",
    labels={"assists": "League Assists", "goals": "League Goals", "league": "League"}
)
fig_scatter.update_traces(textposition="top center")
fig_scatter.update_layout(
    xaxis=dict(range=[0, 15.5], dtick=2),
    yaxis=dict(range=[0, 52], dtick=10),
    height=520
)
fig_scatter.add_annotation(
    x=12, y=46,
    text="<b>Top Right Messi</b><br>46 Goals & 12 Assists",
    showarrow=True,
    arrowhead=2,
    arrowcolor="#d62728",
    ax=-80, ay=15,
    font=dict(color="#d62728", size=13)
)
st.plotly_chart(fig_scatter, use_container_width=True)
st.caption("Sources: Official domestic league statistics (2012/2013) & StatsBomb Open Data.")

st.divider()

# --- 5. COURBE EN CLOCHE : SURPERFORMANCE xG (1 SUR 1,6 MILLION) ---
st.header("3. The 1 in 1.6 Million Anomaly: xG Overperformance (+4.85 σ)")
st.markdown(
    f"Based on **{len(xg_values)} shots** recorded by StatsBomb in La Liga 2012/2013, an average finisher taking "
    f"Messi's exact shots would be expected to score **{total_xg:.2f} goals** (Expected Goals, xG). "
    f"Messi scored **{liga_goals_sb}**."
)

# Calcul analytique exact (Somme de variables de Bernoulli indépendantes : Poisson-Binomiale)
mu = float(np.sum(xg_values))
variance = float(np.sum(xg_values * (1.0 - xg_values)))
sigma = float(np.sqrt(variance))
z_score = (liga_goals_sb - mu) / sigma
p_value = stats.norm.sf(z_score)
one_in_n = int(round(1.0 / p_value)) if p_value > 0 else 1_600_000

# Génération de la courbe normale théorique
x_min = max(0, mu - 4 * sigma)
x_max = max(liga_goals_sb + 4, mu + 6 * sigma)
x_curve = np.linspace(x_min, x_max, 500)
y_curve = stats.norm.pdf(x_curve, loc=mu, scale=sigma)

fig_bell = go.Figure()

# Courbe en cloche principale
fig_bell.add_trace(go.Scatter(
    x=x_curve,
    y=y_curve,
    mode="lines",
    name="Expected Goal Distribution (Average Finisher)",
    line=dict(color="#1f77b4", width=3),
    fill="tozeroy",
    fillcolor="rgba(31, 119, 180, 0.15)"
))

# Zone d'écart-type normal (±1 sigma)
x_1sig = np.linspace(mu - sigma, mu + sigma, 200)
fig_bell.add_trace(go.Scatter(
    x=x_1sig,
    y=stats.norm.pdf(x_1sig, loc=mu, scale=sigma),
    mode="lines",
    name="68% Normal Range (±1σ)",
    line=dict(width=0),
    fill="tozeroy",
    fillcolor="rgba(31, 119, 180, 0.30)"
))

# Ligne verticale : Moyenne attendue (xG)
fig_bell.add_vline(
    x=mu,
    line_dash="dash",
    line_color="#2ca02c",
    annotation_text=f"Expected (xG): {mu:.1f}",
    annotation_position="top left"
)

# Ligne verticale : Réalité Messi (46 buts)
fig_bell.add_vline(
    x=liga_goals_sb,
    line_dash="solid",
    line_width=3,
    line_color="#d62728",
    annotation_text=f"Messi Actual: {liga_goals_sb} goals (+{z_score:.2f}σ)",
    annotation_position="top left",
    annotation_font_color="#d62728"
)

fig_bell.update_layout(
    title=f"Probability Distribution of Goals from Messi's 2012/2013 Shot Quality (1 in {one_in_n:,} Event)",
    xaxis_title="Goals Scored from 198 La Liga Shots",
    yaxis_title="Probability Density",
    height=480,
    showlegend=True
)

st.plotly_chart(fig_bell, use_container_width=True)
st.caption(
    f"Model: Poisson-Binomial normal approximation over n = {len(xg_values)} StatsBomb shot xG values "
    f"(μ = {mu:.2f}, σ = {sigma:.2f}, z = +{z_score:.2f}σ, p ≈ {p_value:.2e})."
)

st.divider()

# --- 6. SÉRIE TEMPORELLE ---
st.header("4. Scoring Consistency Across the Season")

goals_2012_13_dates = goals_original[
    (goals_original["season"] == "2012-13") &
    (goals_original["competition"].isin(selected_competitions))
].copy()

if len(goals_2012_13_dates) > 0:
    goals_2012_13_dates["date"] = pd.to_datetime(goals_2012_13_dates["date"], errors="coerce")
    goals_by_date = (
        goals_2012_13_dates.groupby("date")
        .size()
        .reset_index(name="goals")
        .sort_values("date")
    )

    fig_line = px.line(
        goals_by_date,
        x="date",
        y="goals",
        title="Goals per Match Date (2012/2013)",
        markers=True,
        labels={"date": "Match Date", "goals": "Goals Scored"}
    )
    fig_line.update_yaxes(range=[0, goals_by_date["goals"].max() + 1], dtick=1)
    fig_line.update_traces(line_color="#d62728", marker=dict(size=8))
    st.plotly_chart(fig_line, use_container_width=True)
    st.caption(f"Source: Kaggle Messi Goals Dataset (n = {len(goals_2012_13_dates)} goals shown).")

st.divider()
st.caption("Data Sources: StatsBomb Open Data (La Liga 2012/2013), Kaggle Messi Career Goals Dataset, Esri World Gray Canvas.")