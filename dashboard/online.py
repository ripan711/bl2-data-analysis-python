"""The public version of the dashboard, for Streamlit Community Cloud.

It opens the synthetic data by itself. Files of the visitor or of the server
are never read. On your own computer use start_bl2.py instead.
"""

import os
import runpy
from pathlib import Path

import streamlit as st

os.environ["BL2_ONLINE"] = "1"
if st.context.headers:
    runpy.run_path(str(Path(__file__).with_name("app.py")), run_name="__main__")
else:
    # The server tests the app every few seconds without a browser. Loading the
    # data and drawing all plots for each test would keep it busy all the time.
    st.write("BL2 proton data analysis")
