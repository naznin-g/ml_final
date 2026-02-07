import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
df=pd.read_csv("insurance.csv")
X=df.drop("charges", axis=1)
y=df["charges"]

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
feature_engineering = FunctionTransformer(add_features, validate=False)

numeric_features = ["age", "bmi", "children"]

categorical_features = [
    "sex",
    "smoker",
    "region",
    "age_group",
    "bmi_category"
]
num_transformer=Pipeline( steps=[
     ("imputer", SimpleImputer(strategy="median")),
     ("scaler", StandardScaler())
])
cat_transformer= Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])
preprocessor=ColumnTransformer(
    transformers=[
        ("num", num_transformer, numeric_features),
        ("cat", cat_transformer, categorical_features)
    ]
)
rf_model= RandomForestRegressor(
    n_estimators=200,max_depth=10,random_state=42, n_jobs=-1
)
rf_pipeline=Pipeline(steps=[
    ("feature_engineering", feature_engineering),
    ("preprocessor", preprocessor),
    ("model",rf_model)
])
X_train, X_test, y_train, y_test=train_test_split(
    X, y, test_size=0.2, random_state=42)
rf_pipeline.fit(X_train, y_train)
y_pred=rf_pipeline.predict(X_test)
rmse=np.sqrt(mean_squared_error(y_test, y_pred))
r2=r2_score(y_test, y_pred)
print(f"RMSE: {rmse:.2f}")
print(f"R² Score: {r2:.3f}")
with open("insurance_rf_pipeline.pkl", "wb") as f:
    pickle.dump(rf_pipeline, f)
print("Model saved as insurance_rf_pipeline.pkl")


