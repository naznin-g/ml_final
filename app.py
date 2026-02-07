import gradio as gr
import pandas as pd 
import pickle

def add_features(df):
    df = df.copy()

    # Age group
    df["age_group"] = pd.cut(
        df["age"],
        bins=[0, 25, 45, 65, 120],
        labels=["young", "adult", "middle", "senior"]
    )

    # BMI category
    df["bmi_category"] = pd.cut(
        df["bmi"],
        bins=[0, 18.5, 24.9, 29.9, 100],
        labels=["underweight", "normal", "overweight", "obese"]
    )

    return df


with open("insurance_rf_pipeline.pkl", "rb") as f:
    model=pickle.load(f)
def predict_charges(age, sex, bmi, children, smoker, region):
    input_data=pd.DataFrame([{
    "age": age,
    "sex": sex,
    "bmi": bmi,
    "children": children,
    "smoker": smoker,
    "region": region
}])
    prediction=model.predict(input_data)
    return f"Estimated Insurance Charge:${prediction[0]:.2f}"

interface=gr.Interface(
    fn=predict_charges,
    inputs=[
        gr.Number(label="Age"),
        gr.Dropdown(["male", "female"],label="sex"),
        gr.Number(label="BMI"),
        gr.Number(label="Number of Children"),
        gr.Dropdown(["yes","no"], label="Smoker"),
        gr.Dropdown(["southwest", "southeast", "northwest", "northeast"], label="Region")
        ],
        outputs="text",
        title="Insurance Charge Prediction",
        description="Predict medical insurance charges using a Random Forest model."
        )

interface.launch()