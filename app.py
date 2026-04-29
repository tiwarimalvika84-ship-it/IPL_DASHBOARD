# ------------------ IMPORT LIBRARIES ------------------
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor

# ------------------ PAGE CONFIG ------------------
st.set_page_config(page_title="IPL Dream11 Pro", layout="wide")

# ------------------ CUSTOM CSS FOR PROFESSIONAL UI ------------------
st.markdown("""
<style>
.main {
    background-color: #0e1117;
    color: white;
}
div[data-testid="metric-container"] {
    background-color: #1c1f26;
    padding: 15px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# ------------------ LOGIN SYSTEM ------------------
if "login" not in st.session_state:
    st.session_state.login = False

if not st.session_state.login:
    st.title("🏏 IPL Dream11 Professional Predictor")
    user = st.text_input("Username")
    pwd = st.text_input("Password", type="password")
    if st.button("Login"):
        if user and pwd:
            st.session_state.login = True
            st.rerun()
    st.stop()

# ------------------ LOAD DATA ------------------
@st.cache_data
def load():
    return pd.read_csv("data/ipl_data.csv")

df = load()

# ------------------ DREAM11 SCORE CALCULATION ------------------
df["Score"] = (
    df["Runs"] * 0.3
    + df["Wickets"] * 25
    + df["StrikeRate"] * 0.1
    - df["Economy"] * 2
    + df["Catches"] * 10
)

# ------------------ MATCH SELECTION (TEAM VS TEAM) ------------------
st.sidebar.markdown("## 🏏 Match Selection")

teams = ["CSK","RCB","MI","KKR","SRH","DC","PBKS","RR","LSG","GT"]

team1 = st.sidebar.selectbox("Select Team 1", teams)
team2 = st.sidebar.selectbox("Select Team 2", teams, index=1)

# Filter dataset for selected match
if "Team" in df.columns:
    match_df = df[df["Team"].isin([team1, team2])]
else:
    match_df = df.copy()

# ------------------ NAVIGATION ------------------
page = st.sidebar.radio(
    "Navigation",
    [
        "Welcome Match Center",
        "Dashboard",
        "Visualizations",
        "Player Comparison",
        "Team Generator"
    ]
)

# ------------------ WELCOME MATCH CENTER ------------------
if page == "Welcome Match Center":

    st.title("🏏 Today's Match Center")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"## 🔴 {team1} vs {team2}")
        st.write("📍 Venue: Neutral Venue")
        st.write("🌡️ Pitch: Balanced")
        st.write("☁️ Weather: Clear")

    with col2:
        st.markdown("### Winning Probability")

        prob = pd.DataFrame({
            "Team": [team1, team2],
            "Probability": [55, 45]
        })

        fig = px.pie(prob, names="Team", values="Probability", hole=0.5)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    st.subheader("🔥 Top Fantasy Picks Today")
    top_players = match_df.sort_values("Score", ascending=False).head(5)
    st.table(top_players[["Player", "Role", "Score"]])

    st.subheader("🤖 AI Suggested Captain")
    st.success(top_players.iloc[0]["Player"])

    st.subheader("⚡ AI Suggested Vice Captain")
    st.info(top_players.iloc[1]["Player"])

# ------------------ DASHBOARD ------------------
if page == "Dashboard":

    st.title("📊 Match Performance Dashboard")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Top Player",
        match_df.sort_values("Score", ascending=False).iloc[0]["Player"]
    )
    col2.metric("Average Runs", int(match_df["Runs"].mean()))
    col3.metric(
        "Best Bowler",
        match_df.sort_values("Wickets", ascending=False).iloc[0]["Player"]
    )
    col4.metric("Players in Match", len(match_df))

    st.dataframe(match_df, use_container_width=True)

# ------------------ VISUALIZATIONS ------------------
if page == "Visualizations":

    st.title("📈 Match Visualizations")

    fig = px.bar(
        match_df.sort_values("Runs", ascending=False).head(10),
        x="Player",
        y="Runs",
        color="Role",
        title="Top Run Scorers"
    )
    st.plotly_chart(fig, use_container_width=True)

    fig2 = px.scatter(
        match_df,
        x="Wickets",
        y="Economy",
        color="Role",
        size="Matches",
        title="Bowling Performance"
    )
    st.plotly_chart(fig2, use_container_width=True)

# ------------------ PLAYER COMPARISON ------------------
if page == "Player Comparison":

    st.title("⚔️ Player Comparison Tool")

    p1 = st.selectbox("Player 1", match_df["Player"])
    p2 = st.selectbox("Player 2", match_df["Player"])

    compare = match_df[match_df["Player"].isin([p1, p2])]

    fig = px.bar(
        compare,
        x="Player",
        y=["Runs", "Wickets", "Score"],
        barmode="group",
        title="Player Comparison"
    )
    st.plotly_chart(fig, use_container_width=True)

# ------------------ TEAM GENERATOR ------------------
if page == "Team Generator":

    st.title("🏏 AI Dream11 Team Generator")

    top = match_df.sort_values("Score", ascending=False).head(11)

    captain = top.iloc[0]["Player"]
    vice = top.iloc[1]["Player"]

    st.subheader("Recommended Team")
    st.table(top[["Player", "Role", "Score"]])

    st.success(f"Captain: {captain}")
    st.info(f"Vice Captain: {vice}")

    st.download_button(
        "Download Team",
        top.to_csv(index=False),
        file_name="dream11_team.csv"
    )

    # ------------------ ML MODEL ------------------
    st.subheader("🤖 ML Prediction")

    X = match_df[["Runs", "StrikeRate", "Wickets", "Economy", "Catches"]]
    y = match_df["Score"]

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)

    match_df["Predicted"] = model.predict(X)

    fig3 = px.bar(
        match_df.sort_values("Predicted", ascending=False).head(10),
        x="Player",
        y="Predicted",
        color="Role",
        title="Top Predicted Performers"
    )
    st.plotly_chart(fig3, use_container_width=True)