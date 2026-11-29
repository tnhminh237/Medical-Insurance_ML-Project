from html import escape
from pathlib import Path
import sys

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from prediction import load_bundle, predict
from ui import field_label, header, icon, panel_title

st.set_page_config(
    page_title="MediCost Lab | Dự đoán chi phí y tế",
    page_icon=":material/health_and_safety:",
    layout="wide",
)
st.html("<style>" + (APP_DIR / "style.css").read_text(encoding="utf-8") + "</style>")


def number(value, digits=2):
    return f"{value:,.{digits}f}".replace(",", "_").replace(".", ",").replace("_", ".")


try:
    model, thresholds, metadata, _ = load_bundle()
except Exception as error:
    st.error(f"Chưa thể nạp bộ mô hình: {error}")
    st.stop()

with st.container(key="medicost_shell", gap=None):
    st.html(header())
    with st.container(key="prediction_panel"):
        inputs, output, explanation = st.columns([1.02, 1.04, 2.04], gap="medium")
        with inputs:
            with st.container(key="profile_card", border=True):
                st.html(panel_title("Thông tin người dùng", "person"))
                with st.container(key="profile_fields"):
                    with st.container(key="profile_row_age"):
                        label, control = st.columns([1.2, 1], gap="small", vertical_alignment="center")
                        label.html(field_label("Tuổi", "calendar"))
                        age = control.number_input("Tuổi", min_value=18, max_value=64, value=45, step=1, key="age", label_visibility="collapsed")
                    with st.container(key="profile_row_sex"):
                        label, control = st.columns([1.2, 1], gap="small", vertical_alignment="center")
                        label.html(field_label("Giới tính", "gender"))
                        sex = control.selectbox("Giới tính", ["male", "female"], format_func=lambda v: {"male": "Nam", "female": "Nữ"}[v], key="sex", label_visibility="collapsed")
                    with st.container(key="profile_row_bmi"):
                        label, control = st.columns([1.2, 1], gap="small", vertical_alignment="center")
                        label.html(field_label("BMI", "bmi"))
                        bmi = control.number_input("Chỉ số BMI", min_value=15.96, max_value=53.13, value=30.5, step=.1, key="bmi", label_visibility="collapsed")
                    with st.container(key="profile_row_children"):
                        label, control = st.columns([1.2, 1], gap="small", vertical_alignment="center")
                        label.html(field_label("Số con", "children"))
                        children = control.number_input("Số con", min_value=0, max_value=5, value=1, step=1, key="children", label_visibility="collapsed")
                    with st.container(key="profile_row_smoker"):
                        label, control = st.columns([1.2, 1], gap="small", vertical_alignment="center")
                        label.html(field_label("Hút thuốc", "smoke"))
                        smoker = control.selectbox("Hút thuốc", ["yes", "no"], format_func=lambda v: {"yes": "Có", "no": "Không"}[v], key="smoker", label_visibility="collapsed")
                    with st.container(key="profile_row_region"):
                        label, control = st.columns([1.2, 1], gap="small", vertical_alignment="center")
                        label.html(field_label("Khu vực", "pin"))
                        region_labels = {"southeast": "Đông Nam", "southwest": "Tây Nam", "northeast": "Đông Bắc", "northwest": "Tây Bắc"}
                        region = control.selectbox("Khu vực", list(region_labels), format_func=region_labels.get, key="region", label_visibility="collapsed")
        profile = dict(age=age, sex=sex, bmi=bmi, children=children, smoker=smoker, region=region)
        try:
            result = predict(profile)
        except Exception as error:
            st.error(f"Không thể tính dự đoán: {error}")
            st.stop()
        with output:
            with st.container(key="cost_card", gap="small"):
                st.html(f'<div class="mc-cost-heading">{icon("coins", 39)}<span>Chi phí dự đoán:</span></div>')
                st.metric("Chi phí ước tính (USD/năm)", number(result.cost_usd), label_visibility="collapsed")
            with st.container(key="tier_card"):
                tier_styles = {
                    "Cao": ("#eb727b", "#fff0f2", "#6b3f4a"),
                    "Trung bình": ("#d4a03e", "#fff9e8", "#6d5218"),
                    "Thấp": ("#2caa86", "#eaf9f3", "#1d5a47"),
                }
                tier_color, tier_bg, tier_text = tier_styles[result.cost_tier]
                st.html(
                    f'<style>'
                    f'.st-key-tier_card {{background:{tier_bg};}}'
                    f'.st-key-tier_card [data-testid="stMetricLabel"], '
                    f'.st-key-tier_card [data-testid="stMetricLabel"] p {{color:{tier_text};}}'
                    f'.st-key-tier_card [data-testid="stMetricValue"] {{background:{tier_color};}}'
                    f'</style>'
                )
                st.metric("Mức chi phí", result.cost_tier)
            with st.container(key="medical_illustration", vertical_alignment="center"):
                st.image(str(APP_DIR / "assets" / "medical-care.svg"), width="stretch")
        with explanation:
            with st.container(key="xai_card", border=True):
                st.html(
                    panel_title(
                        "Giải thích dự đoán (XAI)",
                        "network",
                        "Đóng góp của từng đặc trưng vào chi phí dự đoán (SHAP)",
                    )
                )
                contributions = pd.DataFrame({"Đặc trưng": result.contributions_usd.keys(), "Đóng góp (USD)": result.contributions_usd.values()})
                contributions["Hướng"] = np.where(contributions["Đóng góp (USD)"] >= 0, "Tăng chi phí", "Giảm chi phí")
                contributions["Nhãn"] = contributions["Đóng góp (USD)"].map(lambda x: ("+" if x >= 0 else "−") + number(abs(x), 0))
                bmi_contrib = float(result.contributions_usd.get("BMI", 0.0))
                use_high_bmi_label = bmi >= 30 and bmi_contrib > 0
                if use_high_bmi_label:
                    contributions.loc[contributions["Đặc trưng"] == "BMI", "Đặc trưng"] = "BMI cao"
                order = ["Hút thuốc", "BMI cao" if use_high_bmi_label else "BMI", "Tuổi", "Khu vực", "Giới tính", "Số con"]
                values = contributions["Đóng góp (USD)"]
                spread = max(float(values.max() - values.min()), 2000)
                domain = [min(0, float(values.min())) - spread * .22, max(0, float(values.max())) + spread * .24]
                base = alt.Chart(contributions).encode(
                    y=alt.Y("Đặc trưng:N", sort=order, title=None, axis=alt.Axis(labelFontSize=13, labelFontWeight=600, labelLimit=95, domain=False, ticks=False, labelPadding=10)),
                    x=alt.X("Đóng góp (USD):Q", scale=alt.Scale(domain=domain), title="Đóng góp vào chi phí (USD/năm)",
                            axis=alt.Axis(tickCount=5, grid=False, labelFontSize=11, titleFontSize=12, titlePadding=14,
                                          labelExpr="replace(format(datum.value, ',.0f'), ',', '.')")))
                bars = base.mark_bar(size=19, cornerRadiusEnd=3).encode(
                    color=alt.Color("Hướng:N", scale=alt.Scale(domain=["Tăng chi phí", "Giảm chi phí"], range=["#ee737c", "#549ce5"]),
                                    legend=alt.Legend(title=None, orient="bottom", symbolType="square", symbolSize=120, labelFontSize=11)),
                    tooltip=["Đặc trưng:N", alt.Tooltip("Đóng góp (USD):Q", format=",.2f")])
                labels_positive = base.transform_filter(alt.datum["Đóng góp (USD)"] >= 0).mark_text(align="left", dx=7, color="#d75562", fontSize=12, fontWeight=600).encode(text="Nhãn:N")
                labels_negative = base.transform_filter(alt.datum["Đóng góp (USD)"] < 0).mark_text(align="right", dx=-7, color="#337fc3", fontSize=12, fontWeight=600).encode(text="Nhãn:N")
                zero = alt.Chart(pd.DataFrame({"zero": [0]})).mark_rule(color="#8d9eae", strokeWidth=1).encode(x="zero:Q")
                chart = (bars + labels_positive + labels_negative + zero).properties(height=232).configure_view(stroke=None).configure_axis(labelColor="#3a526c", titleColor="#526b82")
                with st.container(key="xai_chart"):
                    st.altair_chart(chart, theme=None, key="local_shap_chart")
                positive = contributions[contributions["Đóng góp (USD)"] > 0].nlargest(2, "Đóng góp (USD)")
                negative = contributions[contributions["Đóng góp (USD)"] < 0].nsmallest(2, "Đóng góp (USD)")
                pos_factors = " và ".join(escape(v) for v in positive["Đặc trưng"])
                neg_factors = " và ".join(escape(v) for v in negative["Đặc trưng"])
                summary = f'Chi phí ở mức <strong>{result.cost_tier.lower()}</strong>.'
                if result.cost_tier == "Thấp" and neg_factors:
                    summary += f' Các đặc trưng làm giảm dự đoán nhiều nhất là <strong>{neg_factors}</strong>.'
                elif result.cost_tier == "Cao" and pos_factors:
                    summary += f' Các đặc trưng làm tăng dự đoán nhiều nhất là <strong>{pos_factors}</strong>.'
                else:
                    parts = []
                    if not positive.empty:
                        parts.append(f'làm tăng nhiều nhất là <strong>{escape(positive.iloc[0]["Đặc trưng"])}</strong>')
                    if not negative.empty:
                        parts.append(f'làm giảm nhiều nhất là <strong>{escape(negative.iloc[0]["Đặc trưng"])}</strong>')
                    if parts:
                        summary += " Đặc trưng " + ", còn ".join(parts) + "."
                st.html(f'<div class="mc-summary">{icon("info", 25)}<div>{summary}</div></div>')
    st.html(f'<div class="mc-proof"><span>Đã kết nối {metadata["model_name"]} · {metadata["train_rows"]:,} mẫu Train · {metadata["test_rows"]:,} mẫu Test</span><span>Thay đổi thông tin để cập nhật dự đoán và SHAP</span></div>')
