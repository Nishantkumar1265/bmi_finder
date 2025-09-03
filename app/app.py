from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)

# Load CSV data (replace with your CSV file path)
url = 'bmiDatasetnew.csv'
bmi_data = pd.read_csv(url)

# Create a LabelEncoder object
le = LabelEncoder() 

# Fit the encoder to the 'Gender' column and transform it
bmi_data['Gender'] = le.fit_transform(bmi_data['Gender'])

# Define features (Gender, Height, Weight) and target variable (BMI Category)
X = bmi_data[['Gender', 'Height(in Cm)', 'Weight(in Kg)']]
Y = bmi_data['BMI_Index']

# Logistic Regression model
model = LogisticRegression(max_iter=100000)
model.fit(X, Y)

# BMI Categories in the correct order
bmi_categories = [
    "Extremely Weak",
    "Weak",
    "Normal", 
    "Overweight",
    "Obesity",
    "Extreme Obesity"
]

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    gender = request.form['gender']
    height = float(request.form['height'])
    weight = float(request.form['weight'])
    
    gender_encoded = le.transform([gender])[0]
    input_features = np.array([[gender_encoded, height, weight]])
    prediction = model.predict(input_features)[0]
    predicted_category = bmi_categories[int(prediction)]
    
    return render_template('result.html', category=predicted_category)

if __name__ == '__main__':
    app.run(debug=True)
