"""Water Quality Assessment System - Aplikasi Web Penilaian Kualitas Air Berbasis Machine Learning."""

from __future__ import annotations

import html
import json
import math
import re
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"

FEATURE_COLUMNS: list[str] = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]

DEFAULT_CORE5: list[str] = ["ph", "Hardness", "Solids", "Chloramines", "Sulfate"]

PARAMETER_SPECS: list[dict[str, Any]] = [
    {
        "column": "ph",
        "label": "pH",
        "unit": "Skala 0-14",
        "min_bound": 0.0,
        "max_bound": 14.0,
        "placeholder": "mis. 7.05 (acuan 6.5-8.5)",
        "short_help": "Tingkat keasaman atau kebasaan air pada skala 0 hingga 14.",
        "description": (
            "Menunjukkan derajat keasaman (pH < 7), netral (pH = 7), atau kebasaan (pH > 7) air. "
            "Air terlalu asam dapat mengikis pipa, sedangkan air terlalu basa cenderung berasa pahit "
            "dan membentuk endapan mineral."
        ),
        "reference": "Acuan umum WHO dan Permenkes RI untuk air minum berada di kisaran pH 6,5 sampai 8,5.",
    },
    {
        "column": "Hardness",
        "label": "Hardness",
        "unit": "mg/L",
        "min_bound": 0.0,
        "max_bound": None,
        "placeholder": "mis. 196.5",
        "short_help": "Kandungan mineral terlarut, terutama ion kalsium dan magnesium.",
        "description": (
            "Kesadahan air menggambarkan konsentrasi garam kalsium (Ca) dan magnesium (Mg) terlarut. "
            "Kesadahan tinggi dapat menimbulkan kerak pada peralatan pemanas air."
        ),
        "reference": "Diukur dalam satuan mg/L setara CaCO3.",
    },
    {
        "column": "Solids",
        "label": "Solids (TDS)",
        "unit": "ppm (mg/L)",
        "min_bound": 0.0,
        "max_bound": None,
        "placeholder": "mis. 20900",
        "short_help": "Total padatan terlarut berupa garam anorganik dan sedikit bahan organik.",
        "description": (
            "Total Dissolved Solids (TDS) mencakup garam anorganik seperti kalsium, magnesium, natrium, "
            "kalium, klorida, dan sulfat terlarut. Kadar tinggi memengaruhi rasa air dan kerak pipa."
        ),
        "reference": (
            "Dokumen WHO (2003; 2022) mencatat TDS < 1.000 mg/L umumnya masih diterima konsumen dari sisi rasa, "
            "dan > 500 mg/L mulai memicu kerak. Dataset Kaggle memiliki rentang nilai yang jauh lebih lebar."
        ),
    },
    {
        "column": "Chloramines",
        "label": "Chloramines",
        "unit": "ppm (mg/L)",
        "min_bound": 0.0,
        "max_bound": None,
        "placeholder": "mis. 7.12",
        "short_help": "Kandungan disinfektan kloramin (gabungan klorin dan amonia).",
        "description": (
            "Kloramin digunakan pada instalasi pengolahan air minum sebagai disinfektan untuk menekan "
            "pertumbuhan mikroorganisme di jaringan distribusi."
        ),
        "reference": "Dosis disinfektan dijaga seimbang agar efektif membunuh mikroba tanpa berlebih.",
    },
    {
        "column": "Sulfate",
        "label": "Sulfate",
        "unit": "mg/L",
        "min_bound": 0.0,
        "max_bound": None,
        "placeholder": "mis. 333.1",
        "short_help": "Senyawa sulfat terlarut yang berasal dari mineral alami atau aktivitas industri.",
        "description": (
            "Sulfat hadir secara alami dalam tanah dan batuan serta dapat larut ke air tanah maupun air permukaan. "
            "Konsentrasi terlalu tinggi dapat memengaruhi rasa air dan memicu gangguan pencernaan ringan."
        ),
        "reference": "Umum dievaluasi bersama kesadahan dan total padatan terlarut.",
    },
    {
        "column": "Conductivity",
        "label": "Conductivity",
        "unit": "uS/cm",
        "min_bound": 0.0,
        "max_bound": None,
        "placeholder": "mis. 424.9",
        "short_help": "Kemampuan air menghantarkan listrik akibat keberadaan ion terlarut.",
        "description": (
            "Konduktivitas listrik mencerminkan jumlah ion terlarut dalam air. Pada air alami, pengukuran ini "
            "sering dipakai sebagai pendekatan cepat untuk memperkirakan total padatan terlarut."
        ),
        "reference": "Diukur dalam mikrosiemens per sentimeter (uS/cm).",
    },
    {
        "column": "Organic_carbon",
        "label": "Organic Carbon",
        "unit": "ppm (mg/L)",
        "min_bound": 0.0,
        "max_bound": None,
        "placeholder": "mis. 14.2",
        "short_help": "Total karbon organik (TOC) dari bahan organik alami maupun sintetis.",
        "description": (
            "Total Organic Carbon (TOC) mengukur jumlah karbon dalam senyawa organik terlarut. "
            "Bahan organik alami dapat bereaksi dengan disinfektan klorin membentuk produk sampingan disinfeksi."
        ),
        "reference": "Dipantau pada pengolahan air untuk mengendalikan pembentukan senyawa sampingan klorinasi.",
    },
    {
        "column": "Trihalomethanes",
        "label": "Trihalomethanes",
        "unit": "ug/L",
        "min_bound": 0.0,
        "max_bound": None,
        "placeholder": "mis. 66.6",
        "short_help": "Produk sampingan disinfeksi (DBP) dari reaksi klorin dengan bahan organik alami.",
        "description": (
            "Trihalomethanes (THM) terbentuk saat klorin bereaksi dengan bahan organik alami dalam air baku. "
            "Paparan jangka panjang pada kadar tinggi menjadi perhatian kesehatan masyarakat."
        ),
        "reference": (
            "Batas regulasi total THM adalah 80 ug/L (US EPA) dan 100 ug/L (Uni Eropa); meta-analisis Helte et al. "
            "(2025) menemukan peningkatan risiko kanker kandung kemih mulai signifikan di atas 41 ug/L."
        ),
    },
    {
        "column": "Turbidity",
        "label": "Turbidity",
        "unit": "NTU",
        "min_bound": 0.0,
        "max_bound": None,
        "placeholder": "mis. 3.97",
        "short_help": "Tingkat kekeruhan air akibat partikel padat tersuspensi.",
        "description": (
            "Kekeruhan mengukur banyaknya cahaya yang tersebar oleh partikel halus di dalam air. "
            "Air yang keruh dapat mengurangi efektivitas disinfeksi karena partikel dapat melindungi mikroba."
        ),
        "reference": "Diukur dalam Nephelometric Turbidity Units (NTU).",
    },
]

SPEC_BY_COLUMN: dict[str, dict[str, Any]] = {spec["column"]: spec for spec in PARAMETER_SPECS}

CLASS_LABELS: dict[int, str] = {
    0: "Tidak Layak Berdasarkan Prediksi Model",
    1: "Layak Berdasarkan Prediksi Model",
}

DISCLAIMER_TEXT = (
    "Hasil prediksi ini dihasilkan oleh model Machine Learning yang dilatih menggunakan Water Potability "
    "Dataset (Kaggle). Sistem ini bukan alat pengukuran langsung, bukan sertifikasi kelayakan air minum, "
    "dan tidak menggantikan pemeriksaan laboratorium resmi maupun standar regulasi yang berlaku."
)

NAV_OPTIONS = ["Beranda", "Penilaian Kualitas Air", "Informasi Parameter"]

NUMERIC_INPUT_PATTERN = r"^\s*[+-]?[0-9]+([.,][0-9]+)?\s*$"
NUMERIC_INPUT_RE = re.compile(NUMERIC_INPUT_PATTERN, re.ASCII)
NUMERIC_CLIENT_ERROR = "Input harus berupa angka (tidak boleh mengandung huruf), misal 7.05 atau 7,05."
MAX_SAFE_NUMERIC_VALUE = 1_000_000_000.0

APP_STYLES = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --wqa-canvas: #F2F6F5;
    --wqa-surface: #FFFFFF;
    --wqa-border: #DCE6E4;
    --wqa-ink: #0F242C;
    --wqa-muted: #4A626B;
    --wqa-marine: #0C2D3A;
    --wqa-teal: #0E6B7E;
    --wqa-teal-soft: #E6F2F5;
    --wqa-ok-bg: #ECF7F2;
    --wqa-ok-border: #1D6F4E;
    --wqa-ok-ink: #103D2B;
    --wqa-no-bg: #FDF1F1;
    --wqa-no-border: #A63434;
    --wqa-no-ink: #5C1B1B;
    --wqa-warn-bg: #FDF5ED;
    --wqa-warn-border: #C26D2D;
    --wqa-warn-ink: #6B3410;
}

/* Sembunyikan chrome bawaan Streamlit dan sidebar agar tampil sebagai aplikasi web utuh */
#MainMenu, footer, [data-testid="stSidebar"], [data-testid="collapsedControl"],
[data-testid="stToolbar"], [data-testid="stDecoration"] {
    display: none !important;
}

header[data-testid="stHeader"] {
    display: none !important;
    pointer-events: none !important;
    background: transparent !important;
    height: 0 !important;
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: var(--wqa-ink);
    background-color: var(--wqa-canvas);
}

.stApp {
    background-color: var(--wqa-canvas);
}

.block-container {
    padding-top: 1.35rem !important;
    padding-bottom: 3rem !important;
    max-width: 1180px !important;
}

/* Top bar brand */
.wqa-brand {
    display: flex;
    align-items: center;
    gap: 0.72rem;
    padding-top: 0.15rem;
}

.wqa-brand-mark {
    width: 36px;
    height: 36px;
    border-radius: 9px;
    background-color: var(--wqa-marine);
    color: #F4F9FA;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.78rem;
    font-weight: 600;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    letter-spacing: 0.04em;
    flex-shrink: 0;
}

.wqa-brand-name {
    font-weight: 700;
    font-size: 1.02rem;
    color: var(--wqa-ink);
    line-height: 1.15;
}

.wqa-brand-sub {
    font-size: 0.78rem;
    color: var(--wqa-muted);
    line-height: 1.2;
}

.wqa-divider {
    height: 1px;
    background-color: var(--wqa-border);
    margin: 0.75rem 0 1.6rem 0;
}

/* Editorial Hero di Beranda */
.wqa-hero {
    position: relative;
    overflow: hidden;
    background-color: var(--wqa-marine);
    color: #F4F9FA;
    border-radius: 16px;
    padding: 2.35rem 2.5rem;
    margin-bottom: 1.65rem;
    box-shadow: 0 10px 28px rgba(12, 45, 58, 0.10);
}

.wqa-hero-motif {
    position: absolute;
    right: -32px;
    top: -32px;
    width: 300px;
    height: 300px;
    opacity: 0.09;
    pointer-events: none;
}

.wqa-hero-kicker {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.78rem;
    color: #9BCAD6;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 0.65rem;
}

.wqa-hero h1 {
    color: #F4F9FA !important;
    font-size: 2.1rem;
    font-weight: 800;
    line-height: 1.18;
    letter-spacing: -0.025em;
    margin: 0 0 0.75rem 0;
    max-width: 720px;
}

.wqa-hero-lead {
    color: #C4DCE3;
    font-size: 1.02rem;
    line-height: 1.6;
    max-width: 680px;
    margin: 0 0 1.4rem 0;
}

.wqa-hero-facts {
    display: flex;
    flex-wrap: wrap;
    gap: 1.4rem;
    border-top: 1px solid rgba(196, 220, 227, 0.18);
    padding-top: 1rem;
    font-size: 0.86rem;
    color: #D7E9EE;
}

.wqa-hero-facts strong {
    font-family: 'IBM Plex Mono', monospace;
    color: #FFFFFF;
    font-weight: 600;
}

/* Kartu umum */
.wqa-card {
    background-color: var(--wqa-surface);
    border: 1px solid var(--wqa-border);
    border-radius: 14px;
    padding: 1.45rem 1.55rem;
    margin-bottom: 1.15rem;
}

.wqa-card-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--wqa-ink);
    margin: 0 0 0.3rem 0;
}

.wqa-card-sub {
    font-size: 0.88rem;
    color: var(--wqa-muted);
    margin: 0 0 1.05rem 0;
    line-height: 1.5;
}

/* Langkah alur pada Beranda */
.wqa-step-list {
    display: flex;
    flex-direction: column;
    gap: 0.85rem;
}

.wqa-step-item {
    display: flex;
    gap: 0.9rem;
    align-items: flex-start;
    padding: 0.75rem 0.9rem;
    border-radius: 10px;
    background-color: #F7FAF9;
    border: 1px solid #E5EEEC;
}

.wqa-step-num {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.8rem;
    font-weight: 600;
    color: var(--wqa-teal);
    background-color: var(--wqa-teal-soft);
    border-radius: 7px;
    min-width: 30px;
    height: 30px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

.wqa-step-head {
    font-weight: 600;
    font-size: 0.93rem;
    color: var(--wqa-ink);
    margin-bottom: 0.15rem;
}

.wqa-step-desc {
    font-size: 0.86rem;
    color: var(--wqa-muted);
    line-height: 1.48;
}

/* Grid metrik nyata */
.wqa-kpi-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.8rem;
    margin: 0.9rem 0 1rem 0;
}

.wqa-kpi {
    background-color: #F7FAF9;
    border: 1px solid #E2ECEA;
    border-radius: 10px;
    padding: 0.9rem 1rem;
}

.wqa-kpi-label {
    font-size: 0.78rem;
    color: var(--wqa-muted);
    font-weight: 600;
    margin-bottom: 0.25rem;
}

.wqa-kpi-value {
    font-family: 'IBM Plex Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 1.42rem;
    font-weight: 600;
    color: var(--wqa-ink);
    line-height: 1.2;
}

.wqa-kpi-note {
    font-size: 0.75rem;
    color: var(--wqa-muted);
    margin-top: 0.2rem;
}

.wqa-meta-row {
    display: flex;
    justify-content: space-between;
    gap: 0.75rem;
    padding: 0.5rem 0;
    border-bottom: 1px solid #EDF3F1;
    font-size: 0.86rem;
}

.wqa-meta-row:last-child {
    border-bottom: none;
    padding-bottom: 0;
}

.wqa-meta-key {
    color: var(--wqa-muted);
}

.wqa-meta-val {
    color: var(--wqa-ink);
    font-weight: 600;
    text-align: right;
}

.wqa-mono {
    font-family: 'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
    font-variant-numeric: tabular-nums;
}

/* Header halaman sub-menu */
.wqa-page-head {
    margin-bottom: 1.2rem;
}

.wqa-page-head h1 {
    font-size: 1.7rem;
    font-weight: 800;
    color: var(--wqa-ink);
    letter-spacing: -0.02em;
    margin: 0 0 0.3rem 0;
}

.wqa-page-head p {
    font-size: 0.95rem;
    color: var(--wqa-muted);
    margin: 0;
}

/* Label kelompok form */
.wqa-group-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid #E5EEEC;
    padding-bottom: 0.45rem;
    margin: 0.25rem 0 0.85rem 0;
}

.wqa-group-title {
    font-size: 0.86rem;
    font-weight: 700;
    color: var(--wqa-ink);
    text-transform: uppercase;
    letter-spacing: 0.04em;
}

.wqa-group-tag {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.74rem;
    color: var(--wqa-teal);
    background-color: var(--wqa-teal-soft);
    padding: 0.15rem 0.5rem;
    border-radius: 6px;
    font-weight: 600;
}

/* Form Streamlit styling bersih */
div[data-testid="stForm"] {
    background-color: var(--wqa-surface);
    border: 1px solid var(--wqa-border);
    border-radius: 14px;
    padding: 1.35rem 1.45rem 1.45rem 1.45rem;
}

/* Sembunyikan instruksi overlay 'Press Enter to submit form' agar tidak menabrak teks input */
[data-testid="InputInstructions"] {
    display: none !important;
}

div[data-testid="stTextInput"] input {
    font-family: 'IBM Plex Mono', monospace !important;
    font-variant-numeric: tabular-nums;
    font-size: 0.94rem !important;
    font-weight: 500 !important;
    color: var(--wqa-ink) !important;
    background-color: #F8FBFA !important;
    border-radius: 8px !important;
    min-height: 42px;
}

div[data-testid="stTextInput"] input::placeholder {
    color: #93A7AE !important;
    font-weight: 400 !important;
    opacity: 1 !important;
}

div[data-testid="stTextInput"] label p {
    font-size: 0.85rem !important;
    font-weight: 600 !important;
    color: var(--wqa-ink) !important;
}

.wqa-preset-label {
    font-size: 0.8rem;
    font-weight: 600;
    color: var(--wqa-muted);
    margin-bottom: 0.4rem;
}

.wqa-preset-note {
    background-color: var(--wqa-teal-soft);
    border: 1px solid #C6E2E8;
    border-radius: 10px;
    padding: 0.65rem 0.9rem;
    color: #0B4A58;
    font-size: 0.83rem;
    line-height: 1.45;
    margin-bottom: 0.9rem;
}

/* Tombol */
div.stButton > button, div[data-testid="stFormSubmitButton"] > button {
    min-height: 44px;
    border-radius: 9px;
    font-weight: 600;
    font-size: 0.9rem;
    cursor: pointer;
    transition: background-color 0.15s ease, border-color 0.15s ease, color 0.15s ease;
}

div.stButton > button[kind="secondary"] {
    background-color: var(--wqa-surface);
    border: 1px solid var(--wqa-border);
    color: var(--wqa-ink);
}

div.stButton > button[kind="secondary"]:hover {
    border-color: var(--wqa-teal);
    color: var(--wqa-teal);
    background-color: #F4FAFB;
}

div.stButton > button[kind="primary"],
div[data-testid="stFormSubmitButton"] > button[kind="primary"] {
    background-color: var(--wqa-teal);
    border: 1px solid var(--wqa-teal);
    color: #FFFFFF;
}

div.stButton > button[kind="primary"]:hover,
div[data-testid="stFormSubmitButton"] > button[kind="primary"]:hover {
    background-color: #0B5666;
    border-color: #0B5666;
}

div.stButton > button:focus-visible,
div[data-testid="stFormSubmitButton"] > button:focus-visible {
    outline: 3px solid var(--wqa-teal);
    outline-offset: 2px;
}

/* Panel Hasil Prediksi */
.wqa-empty-panel {
    background-color: var(--wqa-surface);
    border: 1.5px dashed #C3D4D1;
    border-radius: 14px;
    padding: 2rem 1.5rem;
    text-align: left;
}

.wqa-empty-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--wqa-ink);
    margin-bottom: 0.45rem;
}

.wqa-empty-body {
    font-size: 0.9rem;
    color: var(--wqa-muted);
    line-height: 1.58;
    margin-bottom: 1rem;
}

.wqa-empty-list {
    margin: 0;
    padding-left: 1.1rem;
    font-size: 0.85rem;
    color: var(--wqa-muted);
    line-height: 1.65;
}

.wqa-verdict {
    border-radius: 14px;
    padding: 1.35rem 1.45rem;
    margin-bottom: 1rem;
}

.wqa-verdict-layak {
    background-color: var(--wqa-ok-bg);
    border: 1px solid #B5DFCC;
    border-left: 5px solid var(--wqa-ok-border);
    color: var(--wqa-ok-ink);
}

.wqa-verdict-tidak-layak {
    background-color: var(--wqa-no-bg);
    border: 1px solid #EBC1C1;
    border-left: 5px solid var(--wqa-no-border);
    color: var(--wqa-no-ink);
}

.wqa-verdict-tag {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.76rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 0.3rem;
}

.wqa-verdict-title {
    font-size: 1.28rem;
    font-weight: 800;
    line-height: 1.25;
    margin-bottom: 0.45rem;
}

.wqa-verdict-desc {
    font-size: 0.89rem;
    line-height: 1.52;
}

/* Gauge probabilitas + penanda threshold */
.wqa-gauge-card {
    background-color: var(--wqa-surface);
    border: 1px solid var(--wqa-border);
    border-radius: 14px;
    padding: 1.25rem 1.35rem;
    margin-bottom: 1rem;
}

.wqa-gauge-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 0.6rem;
}

.wqa-gauge-score {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.65rem;
    font-weight: 700;
    color: var(--wqa-ink);
}

.wqa-gauge-track {
    position: relative;
    height: 12px;
    border-radius: 999px;
    background-color: #E5EEEC;
    overflow: visible;
    margin: 0.65rem 0 0.85rem 0;
}

.wqa-gauge-fill-ok {
    height: 100%;
    border-radius: 999px;
    background-color: #1D6F4E;
}

.wqa-gauge-fill-no {
    height: 100%;
    border-radius: 999px;
    background-color: #A63434;
}

.wqa-gauge-thresh {
    position: absolute;
    top: -5px;
    bottom: -5px;
    width: 2.5px;
    background-color: var(--wqa-ink);
    border-radius: 2px;
}

.wqa-gauge-scale {
    display: flex;
    justify-content: space-between;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.74rem;
    color: var(--wqa-muted);
}

/* Range bar ringkas 9 parameter */
.wqa-range-card {
    background-color: var(--wqa-surface);
    border: 1px solid var(--wqa-border);
    border-radius: 14px;
    padding: 1.15rem 1.3rem;
    margin-bottom: 1rem;
}

.wqa-range-row {
    padding: 0.45rem 0;
    border-bottom: 1px solid #EEF4F2;
}

.wqa-range-row:last-child {
    border-bottom: none;
    padding-bottom: 0;
}

.wqa-range-top {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    font-size: 0.83rem;
    margin-bottom: 0.28rem;
}

.wqa-range-name {
    font-weight: 600;
    color: var(--wqa-ink);
}

.wqa-range-val {
    font-family: 'IBM Plex Mono', monospace;
    color: var(--wqa-ink);
    font-size: 0.81rem;
}

.wqa-range-ood {
    color: #9A3B12;
    font-weight: 700;
}

.wqa-range-bar {
    position: relative;
    height: 6px;
    border-radius: 999px;
    background-color: #E7EFED;
}

.wqa-range-dot {
    position: absolute;
    top: -3px;
    width: 12px;
    height: 12px;
    border-radius: 50%;
    transform: translateX(-50%);
    border: 2px solid #FFFFFF;
}

/* Kartu Parameter (Halaman Informasi) */
.wqa-param-card {
    background-color: var(--wqa-surface);
    border: 1px solid var(--wqa-border);
    border-radius: 12px;
    padding: 1.15rem 1.25rem;
    margin-bottom: 0.9rem;
    height: 100%;
}

.wqa-param-top {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 0.6rem;
    margin-bottom: 0.55rem;
}

.wqa-param-name {
    font-size: 1rem;
    font-weight: 700;
    color: var(--wqa-ink);
}

.wqa-param-col {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.76rem;
    color: var(--wqa-muted);
}

.wqa-chip {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 0.16rem 0.5rem;
    border-radius: 6px;
    background-color: #EDF3F2;
    color: var(--wqa-ink);
    white-space: nowrap;
}

.wqa-chip-core {
    background-color: var(--wqa-teal-soft);
    color: var(--wqa-teal);
}

.wqa-param-desc {
    font-size: 0.87rem;
    color: var(--wqa-ink);
    line-height: 1.55;
    margin-bottom: 0.65rem;
}

.wqa-param-ref {
    font-size: 0.8rem;
    color: var(--wqa-muted);
    background-color: #F7FAF9;
    border-radius: 8px;
    padding: 0.55rem 0.7rem;
    line-height: 1.48;
}

/* Disclaimer & Footer */
.wqa-disclaimer {
    background-color: var(--wqa-warn-bg);
    border: 1px solid #E7C3A5;
    border-left: 4px solid var(--wqa-warn-border);
    border-radius: 10px;
    padding: 0.9rem 1.1rem;
    color: var(--wqa-warn-ink);
    font-size: 0.87rem;
    line-height: 1.55;
    margin-top: 0.85rem;
}

.wqa-footer {
    border-top: 1px solid var(--wqa-border);
    margin-top: 2.5rem;
    padding-top: 1rem;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 0.5rem;
    color: var(--wqa-muted);
    font-size: 0.82rem;
}

@media (max-width: 768px) {
    .block-container {
        padding-top: 0.9rem !important;
        padding-left: 0.95rem !important;
        padding-right: 0.95rem !important;
    }
    .wqa-hero {
        padding: 1.55rem 1.35rem;
    }
    .wqa-hero h1 {
        font-size: 1.52rem;
    }
    .wqa-kpi-grid {
        grid-template-columns: 1fr;
    }
}
</style>
"""


def _render_html(markup: str) -> None:
    """Merender blok HTML bersih tanpa baris kosong atau indentasi agar Markdown tidak mengubahnya jadi code block."""
    clean_lines = [line.strip() for line in markup.splitlines() if line.strip()]
    st.markdown("\n".join(clean_lines), unsafe_allow_html=True)


def _inject_styles() -> None:
    st.markdown(APP_STYLES, unsafe_allow_html=True)


def _render_disclaimer_box(prefix: str = "Batasan dan Disclaimer:") -> None:
    _render_html(
        f'<div class="wqa-disclaimer"><strong>{html.escape(prefix)}</strong> '
        f"{html.escape(DISCLAIMER_TEXT)}</div>"
    )


@st.cache_resource
def load_model_artifact(model_path: str = str(MODEL_PATH)) -> tuple[Any | None, str | None]:
    """Memuat pipeline model Joblib satu kali per sesi server dengan error handling aman."""
    path = Path(model_path)
    if not path.exists():
        return (
            None,
            "File model `models/best_model.joblib` belum ditemukan. Jalankan notebook eksperimen "
            "`notebooks/Water_Quality_Assessment_CRISP_DM.ipynb` terlebih dahulu.",
        )
    try:
        model = joblib.load(path)
        return model, None
    except Exception:
        return (
            None,
            "Model gagal dimuat karena berkas rusak atau terdapat perbedaan versi library runtime. "
            "Pastikan dependensi sesuai dengan `requirements.txt`.",
        )


def load_metadata(metadata_path: Path = METADATA_PATH) -> dict[str, Any] | None:
    """Memuat metadata model jika tersedia; mengembalikan None secara aman bila tidak ada atau rusak."""
    if not metadata_path.exists():
        return None
    try:
        with metadata_path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _format_number_clean(val: float) -> str:
    """Memformat angka float secara ringkas tanpa angka nol berlebih di belakang koma."""
    formatted = f"{float(val):.4f}".rstrip("0").rstrip(".")
    return formatted if formatted else "0"


def validate_inputs(values: dict[str, Any]) -> tuple[dict[str, float] | None, list[str]]:
    """Memvalidasi kelengkapan, tipe numerik (mendukung titik dan koma desimal), finite, dan batas fisik dasar."""
    cleaned: dict[str, float] = {}
    errors: list[str] = []

    for spec in PARAMETER_SPECS:
        col = spec["column"]
        label = spec["label"]
        raw = values.get(col)

        if raw is None or (isinstance(raw, str) and raw.strip() == ""):
            errors.append(f"Parameter **{label}** belum diisi.")
            continue

        if isinstance(raw, str):
            normalized = raw.strip()
            if "," in normalized and "." in normalized:
                errors.append(
                    f"Parameter **{label}** tidak valid (gunakan titik atau koma untuk desimal tanpa pemisah ribuan)."
                )
                continue
            if not NUMERIC_INPUT_RE.match(normalized):
                errors.append(
                    f"Parameter **{label}** harus berupa angka dan tidak boleh mengandung huruf (contoh: 7.05 atau 7,05)."
                )
                continue
            parse_target: Any = normalized.replace(",", ".")
        else:
            parse_target = raw

        try:
            num = float(parse_target)
        except (TypeError, ValueError):
            errors.append(
                f"Parameter **{label}** harus berupa angka dan tidak boleh mengandung huruf (contoh: 7.05 atau 7,05)."
            )
            continue

        if not math.isfinite(num):
            errors.append(f"Parameter **{label}** tidak boleh bernilai NaN atau tak hingga.")
            continue

        if abs(num) > MAX_SAFE_NUMERIC_VALUE:
            errors.append(
                f"Parameter **{label}** terlalu besar (maksimal {MAX_SAFE_NUMERIC_VALUE:,.0f})."
            )
            continue

        min_b = spec["min_bound"]
        max_b = spec["max_bound"]
        if min_b is not None and num < min_b:
            errors.append(f"Parameter **{label}** tidak boleh kurang dari {min_b:g} ({spec['unit']}).")
            continue
        if max_b is not None and num > max_b:
            errors.append(f"Parameter **{label}** tidak boleh lebih dari {max_b:g} ({spec['unit']}).")
            continue

        cleaned[col] = num

    if errors:
        return None, errors
    return cleaned, []


def check_out_of_distribution(
    cleaned_values: dict[str, float],
    metadata: dict[str, Any] | None,
) -> list[str]:
    """Mendeteksi nilai input yang valid secara fisik tetapi berada di luar rentang data pelatihan."""
    if not metadata or "training_feature_stats" not in metadata:
        return []

    stats = metadata["training_feature_stats"]
    warnings_list: list[str] = []
    for col in FEATURE_COLUMNS:
        if col not in stats or col not in cleaned_values:
            continue
        col_stats = stats[col]
        val = cleaned_values[col]
        min_v = col_stats.get("min")
        max_v = col_stats.get("max")
        label = SPEC_BY_COLUMN[col]["label"]
        unit = SPEC_BY_COLUMN[col]["unit"]
        if min_v is not None and val < min_v:
            warnings_list.append(
                f"{label} ({val:.4g} {unit}) berada di bawah nilai minimum data latih ({min_v:.4g})."
            )
        elif max_v is not None and val > max_v:
            warnings_list.append(
                f"{label} ({val:.4g} {unit}) melebihi nilai maksimum data latih ({max_v:.4g})."
            )
    return warnings_list


def predict_water_quality(
    model: Any,
    cleaned_values: dict[str, float],
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Menjalankan inferensi satu baris DataFrame secara konsisten dengan pipeline dan threshold model."""
    feature_order = (
        metadata["feature_columns"]
        if metadata and isinstance(metadata.get("feature_columns"), list)
        else FEATURE_COLUMNS
    )
    threshold = float(metadata.get("decision_threshold", 0.50)) if metadata else 0.50

    input_df = pd.DataFrame([[cleaned_values[col] for col in feature_order]], columns=feature_order)

    prob_class_1: float | None = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(input_df)[0]
        prob_class_1 = float(proba[1])
        pred_class = int(prob_class_1 >= threshold)
    else:
        pred_class = int(model.predict(input_df)[0])

    return {
        "pred_class": pred_class,
        "label": CLASS_LABELS[pred_class],
        "prob_class_1": prob_class_1,
        "prob_class_0": (1.0 - prob_class_1) if prob_class_1 is not None else None,
        "threshold": threshold,
        "inputs": dict(cleaned_values),
    }


def _init_session_state() -> None:
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = NAV_OPTIONS[0]
    if "param_filter" not in st.session_state:
        st.session_state["param_filter"] = "Semua (9)"
    if "saved_inputs" not in st.session_state:
        st.session_state["saved_inputs"] = {col: "" for col in FEATURE_COLUMNS}
    if "last_result" not in st.session_state:
        st.session_state["last_result"] = None
    if "last_ood_warnings" not in st.session_state:
        st.session_state["last_ood_warnings"] = []
    if "active_preset_notice" not in st.session_state:
        st.session_state["active_preset_notice"] = None


def _snapshot_form_inputs() -> None:
    """Menyimpan nilai input aktif agar tidak hilang saat pengguna berpindah halaman."""
    saved = st.session_state.setdefault("saved_inputs", {col: "" for col in FEATURE_COLUMNS})
    for col in FEATURE_COLUMNS:
        key = f"input_{col}"
        if key in st.session_state:
            val = st.session_state[key]
            saved[col] = "" if val is None else str(val)


def _hydrate_form_inputs() -> None:
    """Memulihkan nilai input dari saved_inputs saat halaman Penilaian Kualitas Air dibuka kembali."""
    saved = st.session_state.setdefault("saved_inputs", {col: "" for col in FEATURE_COLUMNS})
    for col in FEATURE_COLUMNS:
        key = f"input_{col}"
        if key not in st.session_state:
            st.session_state[key] = saved.get(col, "")


def _apply_preset(
    preset_values: dict[str, float],
    preset_label: str,
    model: Any | None,
    metadata: dict[str, Any] | None,
) -> None:
    saved = st.session_state.setdefault("saved_inputs", {col: "" for col in FEATURE_COLUMNS})
    for col in FEATURE_COLUMNS:
        clean_str = _format_number_clean(preset_values[col])
        st.session_state[f"input_{col}"] = clean_str
        saved[col] = clean_str

    st.session_state["active_preset_notice"] = (
        f"Contoh {preset_label} dari data uji telah dimuat. Anda dapat langsung melihat hasilnya di kanan "
        "atau mengubah angka di formulir lalu menekan Prediksi Kualitas Air."
    )
    if model is not None:
        cleaned, val_errors = validate_inputs(preset_values)
        if not val_errors and cleaned is not None:
            st.session_state["last_result"] = predict_water_quality(model, cleaned, metadata)
            st.session_state["last_ood_warnings"] = check_out_of_distribution(cleaned, metadata)
            return

    st.session_state["last_result"] = None
    st.session_state["last_ood_warnings"] = []


def _reset_form() -> None:
    saved = st.session_state.setdefault("saved_inputs", {col: "" for col in FEATURE_COLUMNS})
    for col in FEATURE_COLUMNS:
        st.session_state[f"input_{col}"] = ""
        saved[col] = ""
    st.session_state["last_result"] = None
    st.session_state["last_ood_warnings"] = []
    st.session_state["active_preset_notice"] = None


def _navigate_to(page_name: str) -> None:
    _snapshot_form_inputs()
    st.session_state["active_page"] = page_name


def render_top_nav() -> None:
    """Top navigation bar menggantikan sidebar bawaan Streamlit."""
    active = st.session_state["active_page"]
    brand_col, nav_col = st.columns([1.15, 1.35], vertical_alignment="center")
    with brand_col:
        _render_html(
            """
            <div class="wqa-brand">
                <div class="wqa-brand-mark" aria-hidden="true">WQA</div>
                <div>
                    <div class="wqa-brand-name">Water Quality Assessment</div>
                    <div class="wqa-brand-sub">Prediksi Kelayakan Air Minum · CRISP-DM</div>
                </div>
            </div>
            """
        )
    with nav_col:
        b1, b2, b3 = st.columns(3, gap="small")
        for col_slot, page_name in zip([b1, b2, b3], NAV_OPTIONS):
            with col_slot:
                st.button(
                    page_name,
                    key=f"nav_{page_name}",
                    type="primary" if active == page_name else "secondary",
                    use_container_width=True,
                    on_click=_navigate_to,
                    args=(page_name,),
                )
    _render_html('<div class="wqa-divider"></div>')


def render_home(metadata: dict[str, Any] | None, model_error: str | None) -> None:
    model_short = html.escape(str(metadata.get("model_name", "Pipeline ML"))) if metadata else "Pipeline ML"
    threshold_str = f"{float(metadata.get('decision_threshold', 0.50)):.2f}" if metadata else "0.50"

    _render_html(
        f"""
        <section class="wqa-hero">
            <svg class="wqa-hero-motif" viewBox="0 0 240 240" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
                <circle cx="120" cy="120" r="38" stroke="#FFFFFF" stroke-width="1.5"/>
                <circle cx="120" cy="120" r="70" stroke="#FFFFFF" stroke-width="1.5"/>
                <circle cx="120" cy="120" r="102" stroke="#FFFFFF" stroke-width="1.5"/>
                <circle cx="120" cy="120" r="118" stroke="#FFFFFF" stroke-width="1" stroke-dasharray="4 6"/>
            </svg>
            <div class="wqa-hero-kicker">Water Quality Assessment System</div>
            <h1>Penilaian Awal Kelayakan Air Minum Berbasis 9 Parameter Kualitas Air</h1>
            <p class="wqa-hero-lead">
                Masukkan hasil pengukuran fisik dan kimia sampel air untuk memperoleh prediksi kategori kelayakan
                serta estimasi probabilitas dari model Machine Learning hasil eksperimen CRISP-DM.
            </p>
            <div class="wqa-hero-facts">
                <div>Dataset: <strong>3.276 sampel</strong> (Kaggle Water Potability)</div>
                <div>Model Aktif: <strong>{model_short}</strong></div>
                <div>Threshold: <strong>{threshold_str}</strong></div>
            </div>
        </section>
        """
    )

    cta1, cta2, _ = st.columns([0.9, 0.9, 1.4], gap="small")
    with cta1:
        st.button(
            "Mulai Penilaian Air",
            key="hero_cta_assess",
            type="primary",
            use_container_width=True,
            on_click=_navigate_to,
            args=("Penilaian Kualitas Air",),
        )
    with cta2:
        st.button(
            "Pelajari 9 Parameter",
            key="hero_cta_info",
            type="secondary",
            use_container_width=True,
            on_click=_navigate_to,
            args=("Informasi Parameter",),
        )

    st.write("")
    col_left, col_right = st.columns([1.22, 1.0], gap="large")

    with col_left:
        _render_html(
            """
            <div class="wqa-card">
                <div class="wqa-card-title">Alur Kerja Penilaian</div>
                <p class="wqa-card-sub">
                    Seluruh proses berjalan lokal di dalam pipeline Python tanpa akun dan tanpa menyimpan riwayat input pengguna.
                </p>
                <div class="wqa-step-list">
                    <div class="wqa-step-item">
                        <div class="wqa-step-num">01</div>
                        <div>
                            <div class="wqa-step-head">Input 9 Parameter Pengukuran</div>
                            <div class="wqa-step-desc">Masukkan nilai hasil uji alat atau laboratorium sesuai satuan masing-masing, atau pilih contoh sampel nyata dari data uji.</div>
                        </div>
                    </div>
                    <div class="wqa-step-item">
                        <div class="wqa-step-num">02</div>
                        <div>
                            <div class="wqa-step-head">Validasi Kelengkapan dan Batas Fisik Dasar</div>
                            <div class="wqa-step-desc">Sistem menolak nilai kosong, non-numerik, pH di luar 0-14, atau konsentrasi negatif sebelum masuk ke model.</div>
                        </div>
                    </div>
                    <div class="wqa-step-item">
                        <div class="wqa-step-num">03</div>
                        <div>
                            <div class="wqa-step-head">Inferensi Pipeline Machine Learning</div>
                            <div class="wqa-step-desc">Pipeline memilih 5 fitur sinyal distribusi utama (CORE5), menerapkan PowerTransformer, KNNImputer, PolynomialFeatures, dan ExtraTreesClassifier.</div>
                        </div>
                    </div>
                    <div class="wqa-step-item">
                        <div class="wqa-step-num">04</div>
                        <div>
                            <div class="wqa-step-head">Verdict, Probabilitas, dan Cek Rentang Latih</div>
                            <div class="wqa-step-desc">Hasil kategori ditampilkan bersama posisi probabilitas terhadap threshold serta peringatan jika ada nilai di luar rentang data pelatihan.</div>
                        </div>
                    </div>
                </div>
            </div>
            """
        )

    with col_right:
        if model_error:
            st.error(model_error)
        elif metadata:
            metrics = metadata.get("test_metrics", {})
            cm = metrics.get("confusion_matrix", {})
            roc_all = metrics.get("roc_auc")
            roc_comp = metrics.get("complete_rows_roc_auc")
            prec1 = metrics.get("precision_class_1")
            rec0 = metrics.get("recall_class_0")
            roc_all_str = f"{float(roc_all):.4f}" if isinstance(roc_all, (int, float)) else "-"
            roc_comp_str = f"{float(roc_comp):.4f}" if isinstance(roc_comp, (int, float)) else "-"
            prec1_str = f"{float(prec1) * 100:.1f}%" if isinstance(prec1, (int, float)) else "-"
            rec0_str = f"{float(rec0) * 100:.1f}%" if isinstance(rec0, (int, float)) else "-"
            fp_count = cm.get("fp", "-")
            total_neg = (cm.get("tn", 0) + cm.get("fp", 0)) if cm else "-"
            core_list = ", ".join(metadata.get("core_signal_features", DEFAULT_CORE5))

            _render_html(
                f"""
                <div class="wqa-card">
                    <div class="wqa-card-title">Ringkasan Evaluasi Model (Testing Set)</div>
                    <p class="wqa-card-sub">
                        Diukur pada 20% data uji terkunci (656 sampel) tanpa kebocoran data. Fokus utama menekan False Positive (air tidak layak terprediksi layak).
                    </p>
                    <div class="wqa-kpi-grid">
                        <div class="wqa-kpi">
                            <div class="wqa-kpi-label">ROC-AUC (Semua Uji)</div>
                            <div class="wqa-kpi-value">{roc_all_str}</div>
                            <div class="wqa-kpi-note">656 sampel testing set</div>
                        </div>
                        <div class="wqa-kpi">
                            <div class="wqa-kpi-label">ROC-AUC (Data Lengkap)</div>
                            <div class="wqa-kpi-value">{roc_comp_str}</div>
                            <div class="wqa-kpi-note">422 sampel pH & Sulfate terisi</div>
                        </div>
                        <div class="wqa-kpi">
                            <div class="wqa-kpi-label">Precision Kelas Layak</div>
                            <div class="wqa-kpi-value">{prec1_str}</div>
                            <div class="wqa-kpi-note">Ketepatan prediksi kelas 1</div>
                        </div>
                        <div class="wqa-kpi">
                            <div class="wqa-kpi-label">Recall Kelas Tidak Layak</div>
                            <div class="wqa-kpi-value">{rec0_str}</div>
                            <div class="wqa-kpi-note">Tersaring dari sampel kelas 0</div>
                        </div>
                    </div>
                    <div class="wqa-meta-row">
                        <span class="wqa-meta-key">False Positive (X_test)</span>
                        <span class="wqa-meta-val wqa-mono">{html.escape(str(fp_count))} / {html.escape(str(total_neg))} sampel kelas 0</span>
                    </div>
                    <div class="wqa-meta-row">
                        <span class="wqa-meta-key">5 Fitur Sinyal Utama</span>
                        <span class="wqa-meta-val wqa-mono" style="font-size:0.79rem;">{html.escape(core_list)}</span>
                    </div>
                </div>
                """
            )
        else:
            st.info("Model aktif tersedia, tetapi berkas metadata tidak ditemukan.")

    _render_disclaimer_box("Disclaimer Sistem:")


def _render_result_panel(
    result: dict[str, Any] | None,
    ood_warnings: list[str],
    metadata: dict[str, Any] | None,
) -> None:
    if result is None:
        _render_html(
            """
            <div class="wqa-empty-panel">
                <div class="wqa-empty-title">Belum Ada Hasil Prediksi</div>
                <div class="wqa-empty-body">
                    Isi seluruh 9 parameter di formulir sebelah kiri atau pilih salah satu tombol contoh sampel,
                    kemudian tekan <strong>Prediksi Kualitas Air</strong>.
                </div>
                <ul class="wqa-empty-list">
                    <li>Kategori prediksi model (Layak / Tidak Layak)</li>
                    <li>Meter probabilitas terhadap threshold keputusan model</li>
                    <li>Posisi setiap nilai input dibanding rentang data pelatihan</li>
                </ul>
            </div>
            """
        )
        return

    is_potable = result["pred_class"] == 1
    if is_potable:
        verdict_cls = "wqa-verdict wqa-verdict-layak"
        verdict_tag = "Verdict Model · Kelas 1"
        verdict_desc = (
            "Pola 9 parameter yang dimasukkan lebih mendekati kelompok sampel berlabel layak "
            "(Potability = 1) pada dataset pelatihan."
        )
    else:
        verdict_cls = "wqa-verdict wqa-verdict-tidak-layak"
        verdict_tag = "Verdict Model · Kelas 0"
        verdict_desc = (
            "Pola 9 parameter yang dimasukkan lebih mendekati kelompok sampel berlabel tidak layak "
            "(Potability = 0) pada dataset pelatihan."
        )

    _render_html(
        f"""
        <div class="{verdict_cls}" role="status" aria-live="polite">
            <div class="wqa-verdict-tag">{verdict_tag}</div>
            <div class="wqa-verdict-title">{html.escape(result['label'])}</div>
            <div class="wqa-verdict-desc">{verdict_desc}</div>
        </div>
        """
    )

    if result["prob_class_1"] is not None:
        p1 = result["prob_class_1"]
        p0 = result["prob_class_0"]
        th = result["threshold"]
        p1_pct = min(max(p1 * 100.0, 0.0), 100.0)
        th_pct = min(max(th * 100.0, 0.0), 100.0)
        fill_cls = "wqa-gauge-fill-ok" if is_potable else "wqa-gauge-fill-no"

        _render_html(
            f"""
            <div class="wqa-gauge-card">
                <div class="wqa-gauge-head">
                    <div>
                        <div class="wqa-kpi-label" style="margin-bottom:0;">Estimasi Probabilitas Kelas Layak (1)</div>
                        <div style="font-size:0.79rem; color:#4A626B;">Kelas Tidak Layak (0): <span class="wqa-mono">{p0 * 100:.1f}%</span></div>
                    </div>
                    <div class="wqa-gauge-score">{p1 * 100:.1f}%</div>
                </div>
                <div class="wqa-gauge-track">
                    <div class="{fill_cls}" style="width:{p1_pct:.1f}%;"></div>
                    <div class="wqa-gauge-thresh" style="left:{th_pct:.1f}%;" title="Threshold {th:.2f}"></div>
                </div>
                <div class="wqa-gauge-scale">
                    <span>0%</span>
                    <span>Threshold {th * 100:.0f}%</span>
                    <span>100%</span>
                </div>
                <div style="font-size:0.78rem; color:#4A626B; margin-top:0.65rem; line-height:1.48;">
                    Angka probabilitas adalah estimasi keyakinan statistik model terhadap pola dataset, bukan tingkat keamanan air sebenarnya.
                </div>
            </div>
            """
        )

    if ood_warnings:
        st.warning(
            "Peringatan rentang data latih (out-of-distribution): terdapat nilai input di luar rentang "
            "data pelatihan sehingga prediksi model berisiko kurang akurat.\n\n"
            + "\n".join(f"- {w}" for w in ood_warnings)
        )

    # Ringkasan posisi 9 parameter terhadap rentang data latih
    train_stats = metadata.get("training_feature_stats", {}) if metadata else {}
    rows_html = []
    for spec in PARAMETER_SPECS:
        col = spec["column"]
        val = result["inputs"][col]
        stat = train_stats.get(col)
        if stat and stat["max"] > stat["min"]:
            is_ood = val < stat["min"] or val > stat["max"]
            pos = ((val - stat["min"]) / (stat["max"] - stat["min"])) * 100.0
            pos_clamped = min(max(pos, 0.0), 100.0)
            dot_color = "#C26D2D" if is_ood else "#0E6B7E"
            val_cls = "wqa-range-val wqa-range-ood" if is_ood else "wqa-range-val"
            ood_suffix = " (luar rentang)" if is_ood else ""
            bar_html = (
                f'<div class="wqa-range-bar">'
                f'<div class="wqa-range-dot" style="left:{pos_clamped:.1f}%; background-color:{dot_color};"></div>'
                f"</div>"
            )
        else:
            val_cls = "wqa-range-val"
            ood_suffix = ""
            bar_html = ""

        rows_html.append(
            f"""
            <div class="wqa-range-row">
                <div class="wqa-range-top">
                    <span class="wqa-range-name">{html.escape(spec['label'])}</span>
                    <span class="{val_cls}">{val:.4g} {html.escape(spec['unit'])}{ood_suffix}</span>
                </div>
                {bar_html}
            </div>
            """
        )

    _render_html(
        f"""
        <div class="wqa-range-card">
            <div class="wqa-card-title" style="font-size:0.93rem; margin-bottom:0.2rem;">Posisi Input terhadap Rentang Data Latih</div>
            <div style="font-size:0.78rem; color:#4A626B; margin-bottom:0.65rem;">Titik biru berada dalam rentang min-maks pelatihan; titik jingga berada di luar rentang.</div>
            {''.join(rows_html)}
        </div>
        """
    )

    _render_disclaimer_box("Batasan dan Disclaimer:")


def render_assessment(
    model: Any | None,
    model_error: str | None,
    metadata: dict[str, Any] | None,
) -> None:
    _render_html(
        """
        <div class="wqa-page-head">
            <h1>Penilaian Kualitas Air</h1>
            <p>Masukkan sembilan parameter kualitas air sesuai satuan, atau coba langsung dengan contoh sampel nyata dari data uji.</p>
        </div>
        """
    )

    if model_error or model is None:
        st.error(model_error or "Model tidak tersedia untuk melakukan prediksi.")
        return

    _hydrate_form_inputs()

    presets = metadata.get("sample_presets", {}) if metadata else {}
    core_set = set(metadata.get("core_signal_features", DEFAULT_CORE5)) if metadata else set(DEFAULT_CORE5)
    core_specs = [s for s in PARAMETER_SPECS if s["column"] in core_set]
    other_specs = [s for s in PARAMETER_SPECS if s["column"] not in core_set]

    # Pisahkan pH sebagai anchor full-width agar 4 fitur CORE5 lainnya rapi dalam grid 2x2 tanpa celah kosong
    ph_spec = next((s for s in core_specs if s["column"] == "ph"), None)
    core_grid_specs = [s for s in core_specs if s["column"] != "ph"]

    form_col, result_col = st.columns([1.28, 1.0], gap="large", vertical_alignment="top")

    with form_col:
        _render_html('<div class="wqa-preset-label">Isi cepat contoh sampel (data uji) atau kosongkan formulir:</div>')
        t1, t2, t3 = st.columns([1.05, 1.25, 0.75], gap="small")
        with t1:
            if "layak" in presets:
                st.button(
                    "Sampel Layak",
                    key="btn_preset_layak",
                    use_container_width=True,
                    on_click=_apply_preset,
                    args=(presets["layak"], "Sampel Layak", model, metadata),
                )
        with t2:
            if "tidak_layak" in presets:
                st.button(
                    "Sampel Tidak Layak",
                    key="btn_preset_tidak_layak",
                    use_container_width=True,
                    on_click=_apply_preset,
                    args=(presets["tidak_layak"], "Sampel Tidak Layak", model, metadata),
                )
        with t3:
            st.button(
                "Reset",
                key="btn_reset_form",
                use_container_width=True,
                on_click=_reset_form,
            )

        if st.session_state.get("active_preset_notice"):
            _render_html(
                f'<div class="wqa-preset-note">{html.escape(st.session_state["active_preset_notice"])}</div>'
            )

        val_error_slot = st.empty()

        with st.form("water_assessment_form", clear_on_submit=False, enter_to_submit=False):
            _render_html(
                """
                <div class="wqa-group-head">
                    <span class="wqa-group-title">Parameter Sinyal Utama</span>
                    <span class="wqa-group-tag">CORE5 · 5 Fitur</span>
                </div>
                """
            )
            if ph_spec is not None:
                st.text_input(
                    label=f"{ph_spec['label']} ({ph_spec['unit']})",
                    key=f"input_{ph_spec['column']}",
                    placeholder=ph_spec["placeholder"],
                    help=ph_spec["short_help"],
                    validate=(NUMERIC_INPUT_PATTERN, NUMERIC_CLIENT_ERROR),
                )

            c_left, c_right = st.columns(2, gap="medium")
            for idx, spec in enumerate(core_grid_specs):
                with c_left if idx % 2 == 0 else c_right:
                    st.text_input(
                        label=f"{spec['label']} ({spec['unit']})",
                        key=f"input_{spec['column']}",
                        placeholder=spec["placeholder"],
                        help=spec["short_help"],
                        validate=(NUMERIC_INPUT_PATTERN, NUMERIC_CLIENT_ERROR),
                    )

            _render_html(
                """
                <div class="wqa-group-head" style="margin-top:0.85rem;">
                    <span class="wqa-group-title">Parameter Pendukung</span>
                    <span class="wqa-group-tag">4 Fitur</span>
                </div>
                <div style="font-size:0.79rem; color:#4A626B; margin:-0.45rem 0 0.7rem 0; line-height:1.45;">
                    Tetap divalidasi dan dibandingkan dengan rentang data latih; skor probabilitas model final difokuskan pada 5 parameter sinyal utama (CORE5).
                </div>
                """
            )
            o_left, o_right = st.columns(2, gap="medium")
            for idx, spec in enumerate(other_specs):
                with o_left if idx % 2 == 0 else o_right:
                    st.text_input(
                        label=f"{spec['label']} ({spec['unit']})",
                        key=f"input_{spec['column']}",
                        placeholder=spec["placeholder"],
                        help=spec["short_help"],
                        validate=(NUMERIC_INPUT_PATTERN, NUMERIC_CLIENT_ERROR),
                    )

            st.caption(
                "Gunakan titik (.) atau koma (,) untuk desimal. Validasi memeriksa kelengkapan dan batas fisik dasar "
                "(pH 0-14, konsentrasi >= 0), bukan penetapan standar keamanan air."
            )
            submitted = st.form_submit_button(
                "Prediksi Kualitas Air",
                type="primary",
                use_container_width=True,
            )

        if submitted:
            _snapshot_form_inputs()
            st.session_state["active_preset_notice"] = None
            raw_values = {col: st.session_state.get(f"input_{col}") for col in FEATURE_COLUMNS}
            cleaned, val_errors = validate_inputs(raw_values)
            if val_errors:
                st.session_state["last_result"] = None
                st.session_state["last_ood_warnings"] = []
                err_lines = "\n".join(f"- {err}" for err in val_errors)
                val_error_slot.error(
                    f"Input belum valid ({len(val_errors)} parameter perlu diperbaiki):\n\n{err_lines}"
                )
            elif cleaned is not None:
                try:
                    with st.spinner("Memproses 9 parameter pada pipeline model..."):
                        result = predict_water_quality(model, cleaned, metadata)
                        ood_warnings = check_out_of_distribution(cleaned, metadata)
                    st.session_state["last_result"] = result
                    st.session_state["last_ood_warnings"] = ood_warnings
                except Exception:
                    st.session_state["last_result"] = None
                    val_error_slot.error(
                        "Terjadi kendala saat memproses prediksi pada pipeline model. "
                        "Silakan periksa kembali nilai input atau muat ulang halaman."
                    )

    with result_col:
        _render_result_panel(
            st.session_state.get("last_result"),
            st.session_state.get("last_ood_warnings", []),
            metadata,
        )


def render_parameter_info(metadata: dict[str, Any] | None) -> None:
    _render_html(
        """
        <div class="wqa-page-head">
            <h1>Informasi Parameter Kualitas Air</h1>
            <p>Penjelasan sembilan parameter fisik dan kimia yang digunakan oleh Water Quality Assessment System beserta satuan dan referensi umumnya.</p>
        </div>
        """
    )

    core_features = set(metadata.get("core_signal_features", DEFAULT_CORE5)) if metadata else set(DEFAULT_CORE5)

    filter_choice = st.segmented_control(
        "Filter Kelompok Parameter",
        options=["Semua (9)", "Sinyal Utama CORE5 (5)", "Pendukung (4)"],
        default="Semua (9)",
        label_visibility="collapsed",
    )
    if filter_choice == "Sinyal Utama CORE5 (5)":
        visible_specs = [s for s in PARAMETER_SPECS if s["column"] in core_features]
    elif filter_choice == "Pendukung (4)":
        visible_specs = [s for s in PARAMETER_SPECS if s["column"] not in core_features]
    else:
        visible_specs = PARAMETER_SPECS

    st.write("")
    for row_start in range(0, len(visible_specs), 2):
        row_items = visible_specs[row_start : row_start + 2]
        cols = st.columns(2, gap="medium")
        for col_slot, spec in zip(cols, row_items):
            is_core = spec["column"] in core_features
            bound_str = (
                f"{spec['min_bound']:g} s.d. {spec['max_bound']:g}"
                if spec["max_bound"] is not None
                else f">= {spec['min_bound']:g}"
            )
            core_chip = '<span class="wqa-chip wqa-chip-core">CORE5</span>' if is_core else ""
            with col_slot:
                _render_html(
                    f"""
                    <article class="wqa-param-card">
                        <div class="wqa-param-top">
                            <div>
                                <div class="wqa-param-name">{html.escape(spec['label'])}</div>
                                <div class="wqa-param-col">Kolom: {html.escape(spec['column'])} · Validasi: {html.escape(bound_str)}</div>
                            </div>
                            <div style="display:flex; gap:0.35rem; align-items:center;">
                                {core_chip}
                                <span class="wqa-chip">{html.escape(spec['unit'])}</span>
                            </div>
                        </div>
                        <div class="wqa-param-desc">{html.escape(spec['description'])}</div>
                        <div class="wqa-param-ref"><strong>Catatan Referensi:</strong> {html.escape(spec['reference'])}</div>
                    </article>
                    """
                )

    _render_disclaimer_box("Catatan Edukatif dan Batasan:")


def main() -> None:
    st.set_page_config(
        page_title="Water Quality Assessment System",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _inject_styles()
    _init_session_state()

    render_top_nav()

    with st.spinner("Memuat pipeline model Machine Learning..."):
        model, model_error = load_model_artifact(str(MODEL_PATH))
    metadata = load_metadata(METADATA_PATH)

    active_page = st.session_state["active_page"]
    if active_page == "Beranda":
        render_home(metadata, model_error)
    elif active_page == "Penilaian Kualitas Air":
        render_assessment(model, model_error, metadata)
    else:
        render_parameter_info(metadata)

    _render_html(
        """
        <div class="wqa-footer">
            <span>Water Quality Assessment System · Proyek Akademik CRISP-DM</span>
            <span>Sumber Dataset: Kaggle Water Potability · Bukan sertifikasi keamanan air minum</span>
        </div>
        """
    )


if __name__ == "__main__":
    main()
