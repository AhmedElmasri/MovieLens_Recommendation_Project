#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
app.py
Streamlit application.
"""

import streamlit as st
import pandas as pd
from pathlib import Path
from inference import recommend

st.set_page_config(page_title="Movie Recommendation System", layout="wide")

st.title("🎬 Movie Recommendation System")

user_id = st.number_input("User ID", min_value=1, value=1)
top_k = st.slider("Top K", 5, 30, 10)

if st.button("Recommend"):
    recs = recommend(int(user_id), top_k)
    st.dataframe(recs)
