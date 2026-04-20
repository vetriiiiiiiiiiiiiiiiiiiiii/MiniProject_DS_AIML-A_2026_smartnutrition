from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from src.model import LABEL_MAP_PATH, MODEL_PATH, load_label_map, load_trained_model, map_to_nutrition, predict_food
from src.preprocessing import NUTRITION_CSV


st.set_page_config(page_title="SmartNutrition", layout="centered")


def load_nutrition_table() -> pd.DataFrame:
    return pd.read_csv(NUTRITION_CSV)


def format_food_name(food_name: str) -> str:
    return food_name.replace("_", " ").title()


st.title("SmartNutrition")
st.caption("Indian food classification with nutrition value estimation.")

st.write(
    "Upload an Indian food image to predict the dish and view the estimated "
    "calories, protein, fat, and carbohydrates."
)

nutrition_table = load_nutrition_table()
if LABEL_MAP_PATH.exists():
    supported_foods = [food_name for _, food_name in sorted(load_label_map().items())]
else:
    supported_foods = nutrition_table["food_name"].tolist()

st.subheader("Supported Foods")
st.write(f"Total classes: {len(supported_foods)}")
st.write(", ".join(format_food_name(food) for food in supported_foods))
exact_count = int((nutrition_table["match_type"] == "exact").sum()) if "match_type" in nutrition_table.columns else len(nutrition_table)
estimated_count = int((nutrition_table["match_type"] == "estimated").sum()) if "match_type" in nutrition_table.columns else 0
if "match_type" in nutrition_table.columns:
    st.caption(
        f"Nutrition mappings: {exact_count} exact matches, {estimated_count} estimated matches."
    )

if not (MODEL_PATH.exists() and LABEL_MAP_PATH.exists()):
    st.warning("No trained model found. Run `python src/model.py` first, then refresh the page.")

uploaded_file = st.file_uploader("Choose a food image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None and MODEL_PATH.exists() and LABEL_MAP_PATH.exists():
    st.image(uploaded_file, caption="Uploaded image", use_container_width=True)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp_file:
        temp_file.write(uploaded_file.getbuffer())
        temp_path = Path(temp_file.name)

    with st.spinner("Predicting..."):
        model = load_trained_model()
        result = predict_food(temp_path, model=model)
        nutrition = map_to_nutrition(result["predicted_label"])

    st.subheader("Prediction")
    st.write(f"**Food name:** {format_food_name(result['predicted_label'])}")
    st.write(f"**Confidence:** {result['confidence']:.2%}")

    st.subheader("Estimated Nutrition")
    st.metric("Calories (kcal)", f"{nutrition['calories']}")
    col1, col2, col3 = st.columns(3)
    col1.metric("Protein (g)", f"{nutrition['protein_g']}")
    col2.metric("Fat (g)", f"{nutrition['fat_g']}")
    col3.metric("Carbs (g)", f"{nutrition['carbs_g']}")
    if "match_type" in nutrition:
        st.caption(
            f"Nutrition mapping: {str(nutrition['match_type']).replace('_', ' ').title()} "
            f"from {nutrition.get('nutrition_source', 'Unknown Source')}"
        )

st.subheader("Nutrition Lookup Table")
display_table = nutrition_table.copy()
display_table["food_name"] = display_table["food_name"].map(format_food_name)
if "match_type" in display_table.columns:
    display_table["match_type"] = display_table["match_type"].astype(str).str.replace("_", " ").str.title()
st.dataframe(display_table, use_container_width=True, hide_index=True)
