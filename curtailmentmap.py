from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Literal
from urllib.parse import urljoin
import argparse
import json
import math
import os
import re
import unicodedata

import pandas as pd
import requests
from difflib import SequenceMatcher
from pypdf import PdfReader

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgba


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"
PDF_DIR = OUT_DIR / "pdfs"

BASE_URL = "https://api.esios.ree.es"
DOCS_URL = f"{BASE_URL}/es/documentations"

COL_NIRE = "% NIRE over Peninsula PDBF (Province)"
COL_CURT = "Curtailment Ratio (Province)"

VALUE_COL_1 = "% NIRE over Peninsula PDBF (Province)"
VALUE_COL_2 = "Curtailment Ratio (Province)"


def esios_headers(api_key: str) -> Dict[str, str]:
    return {
        "Accept": "application/json; application/vnd.esios-api-v1+json",
        "Content-Type": "application/json",
        "x-api-key": api_key,
        "User-Agent": "Mozilla/5.0",
    }
