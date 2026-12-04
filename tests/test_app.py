"""Automated unit and Streamlit AppTest suite covering TDD test cases TC-01 through TC-09."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

import app as water_app

APP_FILE = str(water_app.BASE_DIR / "app.py")

SAMPLE_VALID = {
    "ph": 7.05,
    "Hardness": 196.5,
    "Solids": 20900.0,
    "Chloramines": 7.12,
    "Sulfate": 333.1,
    "Conductivity": 424.9,
    "Organic_carbon": 14.21,
    "Trihalomethanes": 66.57,
    "Turbidity": 3.97,
}


# ---------------- Unit Tests: Validation, OOD, Model Loader, Consistency ----------------


def test_validate_inputs_accepts_valid_values():
    cleaned, errors = water_app.validate_inputs(SAMPLE_VALID)
    assert errors == []
    assert cleaned is not None
    assert list(cleaned.keys()) == water_app.FEATURE_COLUMNS


def test_validate_inputs_accepts_indonesian_comma_decimals_and_rejects_bad_text():
    comma_sample = {k: str(v).replace(".", ",") for k, v in SAMPLE_VALID.items()}
    cleaned, errors = water_app.validate_inputs(comma_sample)
    assert errors == []
    assert cleaned is not None
    assert np.isclose(cleaned["ph"], 7.05)

    bad_sample = dict(comma_sample)
    bad_sample["ph"] = "abc"
    bad_sample["Hardness"] = "7a"
    bad_sample["Chloramines"] = "1e5"
    bad_sample["Solids"] = "20.900,5"
    bad_sample["Sulfate"] = "9" * 200
    bad_sample["Turbidity"] = "\u0663.\u0669\u0667"
    cleaned_bad, errors_bad = water_app.validate_inputs(bad_sample)
    assert cleaned_bad is None
    assert len(errors_bad) == 6
    assert any("tidak boleh mengandung huruf" in e for e in errors_bad)
    assert any("terlalu besar" in e for e in errors_bad)

    assert water_app._format_number_clean(129.0) == "129"
    assert water_app._format_number_clean(7.0500) == "7.05"


def test_validate_inputs_rejects_empty_and_none():
    incomplete = dict(SAMPLE_VALID)
    incomplete["ph"] = None
    incomplete["Sulfate"] = ""
    cleaned, errors = water_app.validate_inputs(incomplete)
    assert cleaned is None
    assert len(errors) == 2
    assert any("pH" in e for e in errors)
    assert any("Sulfate" in e for e in errors)


def test_validate_inputs_rejects_physical_bounds_and_non_finite():
    invalid = dict(SAMPLE_VALID)
    invalid["ph"] = 15.5
    invalid["Turbidity"] = -1.0
    invalid["Solids"] = float("nan")
    cleaned, errors = water_app.validate_inputs(invalid)
    assert cleaned is None
    assert len(errors) == 3


def test_ood_warning_triggers_outside_training_range():
    metadata = water_app.load_metadata()
    assert metadata is not None
    extreme = dict(SAMPLE_VALID)
    extreme["Solids"] = 120000.0
    warnings = water_app.check_out_of_distribution(extreme, metadata)
    assert len(warnings) >= 1
    assert any("Solids" in w for w in warnings)


def test_missing_model_graceful_error(tmp_path: Path):
    missing_path = tmp_path / "does_not_exist.joblib"
    model, err = water_app.load_model_artifact(str(missing_path))
    assert model is None
    assert err is not None
    assert "best_model.joblib" in err


def test_prediction_consistency_with_direct_pipeline():
    """TC-08: Output app helper 100% konsisten dengan pemanggilan langsung pipeline joblib."""
    model = joblib.load(water_app.MODEL_PATH)
    metadata = water_app.load_metadata()
    assert metadata is not None

    df_raw = pd.read_csv(water_app.BASE_DIR / "data" / "water_potability.csv")
    complete_5 = df_raw[water_app.FEATURE_COLUMNS].dropna().head(5)
    threshold = float(metadata["decision_threshold"])

    for _, row in complete_5.iterrows():
        row_dict = row.to_dict()
        app_res = water_app.predict_water_quality(model, row_dict, metadata)

        direct_df = pd.DataFrame([[row_dict[c] for c in water_app.FEATURE_COLUMNS]], columns=water_app.FEATURE_COLUMNS)
        direct_prob = float(model.predict_proba(direct_df)[0, 1])
        direct_cls = int(direct_prob >= threshold)

        assert app_res["pred_class"] == direct_cls
        assert np.isclose(app_res["prob_class_1"], direct_prob, atol=1e-7)


# ---------------- Streamlit AppTest UI Flow Tests (TC-01 s.d. TC-07) ----------------


def _go_to_page(at: AppTest, page_name: str) -> AppTest:
    at.button(key=f"nav_{page_name}").click().run()
    return at


def test_tc01_home_page_renders_cleanly():
    at = AppTest.from_file(APP_FILE, default_timeout=15).run()
    assert not at.exception
    assert any("Water Quality Assessment System" in m.value for m in at.markdown)
    assert any("Disclaimer Sistem" in m.value for m in at.markdown)
    assert any("Ringkasan Evaluasi Model" in m.value for m in at.markdown)
    # Klik CTA utama di Beranda berpindah ke halaman Penilaian Kualitas Air
    at.button(key="hero_cta_assess").click().run()
    assert not at.exception
    assert at.session_state["active_page"] == "Penilaian Kualitas Air"


def test_tc02_parameter_info_page_renders_all_nine():
    at = AppTest.from_file(APP_FILE, default_timeout=15).run()
    _go_to_page(at, "Informasi Parameter")
    assert not at.exception
    assert any("Informasi Parameter Kualitas Air" in m.value for m in at.markdown)
    card_count = sum(1 for m in at.markdown if 'class="wqa-param-card"' in m.value)
    assert card_count == 9


def test_tc03_empty_form_shows_validation_error():
    at = AppTest.from_file(APP_FILE, default_timeout=15).run()
    _go_to_page(at, "Penilaian Kualitas Air")
    assert not at.exception
    assert any("Belum Ada Hasil Prediksi" in m.value for m in at.markdown)
    at.button[-1].click().run()
    assert not at.exception
    assert len(at.error) >= 1
    assert "Input belum valid" in at.error[0].value


def test_tc04_invalid_physical_bounds_blocked():
    at = AppTest.from_file(APP_FILE, default_timeout=15).run()
    _go_to_page(at, "Penilaian Kualitas Air")
    at.button(key="btn_preset_layak").click().run()
    at.text_input(key="input_ph").set_value("15.5")
    at.text_input(key="input_Turbidity").set_value("-1")
    at.button[-1].click().run()
    assert not at.exception
    assert len(at.error) >= 1
    assert "Input belum valid" in at.error[0].value


def test_tc04b_alphabetic_input_shows_numeric_error():
    at = AppTest.from_file(APP_FILE, default_timeout=15).run()
    _go_to_page(at, "Penilaian Kualitas Air")
    at.button(key="btn_preset_layak").click().run()
    at.text_input(key="input_ph").set_value("tujuh")
    at.button[-1].click().run()
    assert not at.exception
    assert len(at.error) >= 1
    assert "tidak boleh mengandung huruf" in at.error[0].value


def test_tc05_and_tc06_presets_prediction_and_reset():
    at = AppTest.from_file(APP_FILE, default_timeout=15).run()
    _go_to_page(at, "Penilaian Kualitas Air")

    # Preset Layak 1-klik langsung menampilkan verdict Kelas 1 + Gauge + Range Bar
    at.button(key="btn_preset_layak").click().run()
    assert not at.exception
    assert any("Layak Berdasarkan Prediksi Model" in m.value for m in at.markdown)
    assert any('class="wqa-verdict wqa-verdict-layak"' in m.value for m in at.markdown)
    assert any('class="wqa-gauge-card"' in m.value for m in at.markdown)
    assert any('class="wqa-range-card"' in m.value for m in at.markdown)

    # Preset Tidak Layak 1-klik langsung menampilkan verdict Kelas 0 (bukan st.error)
    at.button(key="btn_preset_tidak_layak").click().run()
    assert not at.exception
    assert any("Tidak Layak Berdasarkan Prediksi Model" in m.value for m in at.markdown)
    assert any('class="wqa-verdict wqa-verdict-tidak-layak"' in m.value for m in at.markdown)
    assert len(at.error) == 0

    # Pindah ke Informasi Parameter lalu kembali: nilai input tetap tersimpan (tidak hilang)
    ph_before_nav = at.text_input(key="input_ph").value
    assert ph_before_nav != ""
    _go_to_page(at, "Informasi Parameter")
    _go_to_page(at, "Penilaian Kualitas Air")
    assert at.text_input(key="input_ph").value == ph_before_nav

    # Reset Form -> semua input kembali kosong ("") dan kembali ke empty state
    at.button(key="btn_reset_form").click().run()
    assert not at.exception
    assert at.session_state["last_result"] is None
    assert at.text_input(key="input_ph").value == ""
    assert any("Belum Ada Hasil Prediksi" in m.value for m in at.markdown)


def test_tc07_ood_input_still_predicts_with_warning():
    at = AppTest.from_file(APP_FILE, default_timeout=15).run()
    _go_to_page(at, "Penilaian Kualitas Air")
    at.button(key="btn_preset_layak").click().run()
    at.text_input(key="input_Solids").set_value("95000")
    at.button[-1].click().run()
    assert not at.exception
    assert any("out-of-distribution" in w.value.lower() for w in at.warning)


def _assert_no_broken_html_blocks(at: AppTest) -> None:
    """Pastikan tidak ada blok HTML yang punya baris kosong atau indentasi >= 4 spasi (rawan jadi code block Markdown)."""
    for md in at.markdown:
        text = md.value
        if "<style>" in text or "<" not in text:
            continue
        lines = text.splitlines()
        assert all(line.strip() != "" for line in lines), f"Baris kosong dalam blok HTML: {text[:120]!r}"
        assert all(not line.startswith("    ") for line in lines), (
            f"Indentasi >= 4 spasi dalam blok HTML: {text[:120]!r}"
        )


def test_html_blocks_never_trigger_markdown_code_blocks():
    at = AppTest.from_file(APP_FILE, default_timeout=15).run()
    _assert_no_broken_html_blocks(at)

    _go_to_page(at, "Informasi Parameter")
    _assert_no_broken_html_blocks(at)

    _go_to_page(at, "Penilaian Kualitas Air")
    _assert_no_broken_html_blocks(at)
    at.button(key="btn_preset_layak").click().run()
    at.button[-1].click().run()
    _assert_no_broken_html_blocks(at)
    at.button(key="btn_preset_tidak_layak").click().run()
    at.button[-1].click().run()
    _assert_no_broken_html_blocks(at)
