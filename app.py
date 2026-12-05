"""Urdu Podcast Emotion Analyzer - Streamlit app (Task 5).

Run locally:  streamlit run app.py
"""
import time

import pandas as pd
import plotly.express as px
import streamlit as st

from core import load_model, predict, trend_table, validate

st.set_page_config(page_title="Urdu Podcast Emotion Analyzer", layout="wide")


@st.cache_resource(show_spinner="Loading the text encoder and emotion model (first time only)...")
def get_model():
    return load_model()   # loaded once per server process, then cached


st.title("Urdu Podcast Emotion Analyzer")
st.write("Upload a CSV of a transcribed podcast episode (one row per clip) with at least the columns "
         "`start_s` (clip start in seconds) and `transcript` (Urdu text). "
         "The app predicts the emotion of every clip and shows how emotions change over the episode.")

model = get_model()
config = model["config"]
bin_minutes = config["bin_minutes"]

uploaded_file = st.file_uploader("Episode CSV", type=["csv"])
if uploaded_file is None:
    st.info("Waiting for a CSV file.")
    st.stop()

try:
    episode_df = pd.read_csv(uploaded_file, encoding="utf-8-sig")
except Exception as error:
    st.error(f"Could not read the file as CSV: {error}")
    st.stop()

errors = validate(episode_df)
if errors:
    for message in errors:
        st.error(message)
    st.stop()

st.success(f"Loaded {len(episode_df)} clips.")
progress_bar = st.progress(0.0, text="Predicting emotions...")
start_time = time.time()
predictions = predict(episode_df, model,
                      progress_callback=lambda done: progress_bar.progress(done, text=f"Predicting emotions... {done:.0%}"))
progress_bar.progress(1.0, text=f"Done: {len(predictions)} clips in {time.time() - start_time:.1f} s")
predictions["minute"] = (predictions["start_s"] / 60).round(2)

# 1. table of predictions
st.subheader("Predicted emotion per clip")
table_columns = ["start_s", "predicted_emotion", "confidence", "transcript"]
st.dataframe(predictions[table_columns], width="stretch", height=350)
st.download_button("Download predictions (CSV)",
                   predictions.drop(columns=["minute"]).to_csv(index=False).encode("utf-8-sig"),
                   file_name="emotion_predictions.csv", mime="text/csv",
                   on_click="ignore")   # downloading must not re-run the predictions

# 2. emotion trend graph (share of each emotion per bin)
st.subheader(f"Emotion trends ({bin_minutes}-minute bins)")
trend = trend_table(predictions, bin_minutes)
trend_long = trend.reset_index().melt(id_vars="minutes", var_name="emotion", value_name="share")
trend_figure = px.area(trend_long, x="minutes", y="share", color="emotion",
                       category_orders={"minutes": list(trend.index)})
trend_figure.update_layout(yaxis_tickformat=".0%", xaxis_title="minutes from start", yaxis_title="share of clips")
st.plotly_chart(trend_figure, width="stretch")

# 3. per-clip emotion timeline
st.subheader("Per-clip emotion timeline")
timeline_figure = px.scatter(predictions, x="minute", y="predicted_emotion", color="predicted_emotion",
                             hover_data=["start_s", "confidence"])
timeline_figure.update_layout(showlegend=False, xaxis_title="minutes from start", yaxis_title="", height=420)
st.plotly_chart(timeline_figure, width="stretch")
