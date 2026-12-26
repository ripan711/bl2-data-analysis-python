"""The public version of the dashboard, for Streamlit Community Cloud.

It opens the synthetic data by itself. Files of the visitor or of the server
are never read. On your own computer use start_bl2.py instead.
"""

import os
import runpy
from pathlib import Path

os.environ["BL2_ONLINE"] = "1"
runpy.run_path(str(Path(__file__).with_name("app.py")), run_name="__main__")
