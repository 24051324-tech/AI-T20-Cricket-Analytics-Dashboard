import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="🏏 AI T20 Cricket Analytics Dashboard",
    page_icon="🏏",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

.main {
    background-color: #f5f7fa;
}

.big-title {
    text-align:center;
    color:#1565C0;
    font-size:50px;
    font-weight:bold;
}

.subtitle {
    text-align:center;
    color:gray;
    font-size:20px;
    margin-bottom:20px;
}

.metric-container {
    background:white;
    padding:10px;
    border-radius:15px;
    box-shadow:0px 2px 8px rgba(0,0,0,0.1);
}

.prediction-box {
    background:linear-gradient(90deg,#1565C0,#42A5F5);
    padding:30px;
    border-radius:20px;
    text-align:center;
    color:white;
}

.stButton > button {
    width:100%;
    height:55px;
    border-radius:10px;
    font-size:20px;
    background-color:#1565C0;
    color:white;
}

</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------

model = pickle.load(open("t20_score_predictor.pkl", "rb"))

# ---------------- HEADER ----------------

st.markdown(
    '<p class="big-title">🏏 AI T20 Cricket Analytics Dashboard</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Predict First Innings Scores Using Machine Learning</p>',
    unsafe_allow_html=True
)

# ---------------- CRICKET IMAGE ----------------

st.image(
    "https://images.unsplash.com/photo-1540747913346-19e32dc3e97e",
    use_container_width=True
)

# ---------------- TEAMS ----------------

teams = [
    "India",
    "Australia",
    "England",
    "Pakistan",
    "South Africa",
    "New Zealand",
    "Sri Lanka",
    "Bangladesh",
    "West Indies",
    "Afghanistan"
]

venues = [
    "Wankhede Stadium",
    "Eden Gardens",
    "M Chinnaswamy Stadium",
    "Narendra Modi Stadium",
    "Melbourne Cricket Ground",
    "Lord's",
    "Dubai International Stadium"
]

# ---------------- INPUTS ----------------

col1, col2 = st.columns(2)

with col1:

    batting_team = st.selectbox(
        "🏏 Batting Team",
        teams
    )

    current_runs = st.number_input(
        "Current Runs",
        min_value=0,
        value=80
    )

    current_wickets = st.number_input(
        "Current Wickets",
        min_value=0,
        max_value=10,
        value=2
    )

    current_rr = st.number_input(
        "Current Run Rate",
        min_value=0.0,
        value=8.0
    )

with col2:

    venue = st.selectbox(
        "📍 Venue",
        venues
    )

    over = st.number_input(
        "Overs Completed",
        min_value=0.0,
        max_value=20.0,
        value=10.0
    )

    ball_number = st.number_input(
        "Ball Number",
        min_value=0,
        max_value=6,
        value=0
    )

    balls_left = st.number_input(
        "Balls Left",
        min_value=0,
        value=60
    )

runs_left = st.number_input(
    "Runs Left",
    min_value=0,
    value=70
)

# ---------------- LIVE DASHBOARD ----------------

st.markdown("## 📊 Live Match Dashboard")

m1, m2, m3, m4 = st.columns(4)

m1.metric("Runs", current_runs)
m2.metric("Wickets", current_wickets)
m3.metric("CRR", round(current_rr,2))
m4.metric("Balls Left", balls_left)

# ---------------- OVER PROGRESS ----------------

st.markdown("### ⏳ Innings Progress")

progress = over / 20

st.progress(progress)

st.write(f"{over} overs completed out of 20")

# ---------------- PREDICTION ----------------

if st.button("🚀 Predict Final Score"):

    input_df = pd.DataFrame({

        'batting_team':[batting_team],
        'venue':[venue],
        'over':[over],
        'ball_number':[ball_number],
        'current_runs':[current_runs],
        'current_wickets':[current_wickets],
        'current_rr':[current_rr],
        'runs_left':[runs_left],
        'balls_left':[balls_left]

    })

    prediction = model.predict(input_df)[0]


    # Prediction Card

    st.markdown(
        f"""
        <div class="prediction-box">
            <h1>{int(prediction)}</h1>
            <h3>Predicted Final Score</h3>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")

    # Range

    st.metric(
        "Likely Score Range",
        f"{int(prediction-10)} - {int(prediction+10)}"
    )

    # Score Analysis

    st.markdown("## 📈 Match Analysis")

    if prediction < 140:

        st.error("⚠️ Below Average T20 Score")

    elif prediction < 170:

        st.warning("👍 Competitive Total")

    elif prediction < 200:

        st.success("🔥 Strong Total")

    else:

        st.balloons()

        st.success("🚀 Match Winning Total")

    # Chart

    scores = [
        prediction - 15,
        prediction,
        prediction + 15
    ]

    labels = [
        "Low",
        "Expected",
        "High"
    ]

    fig, ax = plt.subplots(figsize=(6,4))

    ax.bar(labels, scores)

    ax.set_title("Predicted Score Range")

    st.pyplot(fig)

# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown(
"""
<center>
Built with ❤️ using Python | Scikit-Learn | Streamlit
</center>
""",
unsafe_allow_html=True
)
# ---------------- SIDEBAR METRICS ----------------

st.sidebar.header("📊 Model Performance")

st.sidebar.metric("MAE", "25.4")
st.sidebar.metric("R² Score", "0.50")

# ---------------- ABOUT PROJECT ----------------

with st.expander("ℹ️ About Project"):

    st.write("""
    This project predicts T20 first innings scores using
    Machine Learning trained on ball-by-ball cricket data.

    Technologies Used:
    • Python
    • Pandas
    • Scikit-Learn
    • Streamlit
    """)