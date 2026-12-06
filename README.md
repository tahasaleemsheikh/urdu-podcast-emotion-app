# Urdu Podcast Emotion Analyzer (Streamlit)

**Live app:** https://urdu-podcast-emotion-app-n7ef6m7dsoc6dftlugyn2t.streamlit.app/

**Group members:** Taha Saleem (23F-0517) · Amna Noor (23F-0811)

Upload a CSV of a transcribed podcast episode with at least the columns `start_s` and `transcript`.
The app predicts one of 11 emotions per clip and shows:

1. a table of predictions (downloadable as CSV),
2. the emotion trend over the episode (share of each emotion per 5-minute bin),
3. a per-clip emotion timeline.

The text encoder is downloaded from the Hugging Face Hub on first start and cached together with the classifier
(`st.cache_resource`), so it is loaded only once.

## Files

```
app.py            Streamlit UI
core.py           model loading + prediction (no UI)
app_model/        config.json + head.pt   <- produced by the training notebook
requirements.txt
```

This repository contains **only code and trained weights**. No project data, audio or labels.

## Deploy on Streamlit Community Cloud

1. Copy the `app_model/` folder from the notebook output into this folder (so `app_model/config.json` exists).
2. Push this folder to a GitHub repository.
3. On https://share.streamlit.io choose *New app*, then pick the repo, the branch and `app.py`, and deploy.

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```
