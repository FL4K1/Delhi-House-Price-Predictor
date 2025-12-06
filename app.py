from flask import Flask, request, render_template
import joblib
import pandas as pd

app = Flask(__name__)

# 1. Load your trained model
# We load the dictionary we saved (it has the model AND the column names)
model_data = joblib.load('delhi_house_model_final.pkl')
model = model_data['model']
model_columns = model_data['columns']

# 2. Define the "Home" page
@app.route('/')
def home():
    return render_template('index.html')

# 3. Define the "Predict" function
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get data from the form
        area = float(request.form['area'])
        bhk = int(request.form['bhk'])
        bathrooms = int(request.form['bathrooms'])
        parking = int(request.form['parking'])
        furnishing = request.form['furnishing'] # 'Semi-Furnished', 'Unfurnished', 'Furnished'
        type_ = request.form['type']            # 'Apartment', 'Builder_Floor'
        
        # WEALTH & CONNECTIVITY LOGIC (Must match your training code!)
        # We ask the user for a "Locality Score" (1-5) to keep it simple for now,
        # or you can add the full text-mapping logic here if you want to be fancy.
        # Let's use the inputs directly for simplicity.
        wealth_score = int(request.form['wealth_score'])
        conn_score = int(request.form['conn_score'])

        # Create a DataFrame for the model
        input_data = pd.DataFrame([[area, bhk, bathrooms, parking, wealth_score, conn_score]],
                                  columns=['Area', 'BHK', 'Bathroom', 'Parking', 'Wealth_Score', 'Conn_Score'])

        # Handle One-Hot Encoding (Furnishing & Type)
        # We create dummy columns for all possibilities and set them to 0
        for col in model_columns:
            if col not in input_data.columns:
                input_data[col] = 0

        # Set the user's specific choice to 1
        if f'Furnishing_{furnishing}' in input_data.columns:
            input_data[f'Furnishing_{furnishing}'] = 1
        if f'Type_{type_}' in input_data.columns:
            input_data[f'Type_{type_}'] = 1

        # Reorder columns to match EXACTLY what the model expects
        input_data = input_data[model_columns]

        # Predict!
        prediction = model.predict(input_data)[0]
        
        # Convert to Crores/Lakhs for better reading
        if prediction >= 10000000:
            output = f"₹ {prediction/10000000:.2f} Crores"
        else:
            output = f"₹ {prediction/100000:.2f} Lakhs"

        return render_template('index.html', prediction_text=f'Estimated House Price: {output}')

    except Exception as e:
        return render_template('index.html', prediction_text=f'Error: {str(e)}')

if __name__ == "__main__":
    app.run(debug=True)