import streamlit as st
import joblib
import numpy as np

# 1. Page Setup
st.set_page_config(page_title="Iris Prediction ", layout="centered")

# 2. Load the model
model = joblib.load("GradientBoostingClassifier.pkl")

# 3. App Title (Clean version)
st.title("Iris Species Prediction")
st.write("Adjust the measurements below and click predict to see the result.")

# 4. Inputs on the same page (No sidebar)
sepal_l = st.slider("Sepal Length", 0.1, 8.0, 5.1)
sepal_w = st.slider("Sepal Width", 0.1, 4.5, 3.5)
petal_l = st.slider("Petal Length", 0.1, 7.0, 1.4)
petal_w = st.slider("Petal Width", 0.1, 2.5, 0.2)

# Data for results
flower_info = {
    'Setosa': "https://upload.wikimedia.org/wikipedia/commons/5/56/Kosaciec_szczecinkowaty_Iris_setosa.jpg",
    'Versicolor': "https://upload.wikimedia.org/wikipedia/commons/4/41/Iris_versicolor_3.jpg",
    'Virginica': "https://upload.wikimedia.org/wikipedia/commons/9/9f/Iris_virginica.jpg"
}
target_names = ['Setosa', 'Versicolor', 'Virginica']

# 5. Prediction and Picture below
if st.button("Predict"):
    features = np.array([[sepal_l, sepal_w, petal_l, petal_w]])
    prediction = model.predict(features)
    result = target_names[prediction[0]]
    
    st.markdown("---")
    st.subheader(f"Predicted Species: Iris-{result}")
    # Displaying the image directly below the result
    st.image(flower_info[result], caption=f"Iris {result}", width=400)