from django.shortcuts import render
import pandas as pd
import joblib
import os
import warnings

# Suppress FutureWarnings (optional, but keeps logs cleaner)
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=UserWarning)
APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE_PATH = os.path.join(APP_DIR, 'flood_model.pkl')
COLUMNS_FILE_PATH = os.path.join(APP_DIR, 'flood_model_columns.pkl')

# Load the trained model and the column names
try:
    MODEL = joblib.load(MODEL_FILE_PATH)
    MODEL_COLUMNS = joblib.load(COLUMNS_FILE_PATH)
    print("Flood model and columns loaded successfully.")

except FileNotFoundError:
    print(f"ERROR: Model or columns file not found.")
    print(f"       Looked for '{os.path.basename(MODEL_FILE_PATH)}' and '{os.path.basename(COLUMNS_FILE_PATH)}' in {APP_DIR}")
    MODEL = None
    MODEL_COLUMNS = []

except Exception as e:
    print(f"Error loading model or columns: {e}")
    MODEL = None
    MODEL_COLUMNS = []

# --- Views ---

def index(request):
    """Renders the main prediction page."""
    # Start with an empty context or minimal required context
    context = {}
    # Optionally pass model features if needed by template (current template doesn't)
    # context = {'model_features': MODEL_COLUMNS}
    return render(request, 'predictor_app/index.html', context)

def predict(request):
    """Handles the prediction request from the form."""
    context = {} # Start fresh context for the response

    if request.method == 'POST' and MODEL is not None and MODEL_COLUMNS:
        try:
            # Get all feature values from the form, converting to float
            input_data = {}
            missing_cols = []
            invalid_cols = [] # Track columns with invalid float conversion

            for col in MODEL_COLUMNS:
                value_str = request.POST.get(col)

                # --- FIX: Handle empty strings explicitly ---
                if value_str is None or value_str.strip() == '': # Check for None or empty/whitespace string
                    missing_cols.append(col)
                    input_data[col] = 0.0 # Default to 0.0 float if missing or empty
                else:
                    # Try converting to float, handle potential errors
                    try:
                        input_data[col] = float(value_str)
                    except ValueError:
                        invalid_cols.append(col)
                        input_data[col] = 0.0 # Default if conversion fails
                # --- End FIX ---

            if missing_cols:
                 print(f"Warning: Missing/empty input values for: {', '.join(missing_cols)}. Defaulting to 0.0.")
            if invalid_cols:
                 print(f"Warning: Invalid non-numeric input for: {', '.join(invalid_cols)}. Defaulting to 0.0.")
                 # Raise a specific error to the user
                 context['prediction_text'] = f"Invalid input. Please enter numbers only for: {', '.join(invalid_cols)}."
                 return render(request, 'predictor_app/index.html', context)


            # Create DataFrame exactly matching the training columns order
            input_df = pd.DataFrame([input_data])
            # Ensure columns exist and are in the correct order
            input_df = input_df.reindex(columns=MODEL_COLUMNS, fill_value=0.0)


            # --- Make Prediction ---
            # RandomForestRegressor's predict() gives the probability directly
            probability = MODEL.predict(input_df)[0]

            # Clip probability to be between 0.0 and 1.0
            probability = max(0.0, min(1.0, probability))

            risk_percent = round(probability * 100, 2)

            # Determine risk level based on probability
            if probability >= 0.7:
                risk_level = "High"
                prediction_text = f"High Risk: {risk_percent}% probability of flood."
            elif probability >= 0.4:
                risk_level = "Medium"
                prediction_text = f"Medium Risk: {risk_percent}% probability of flood."
            else:
                risk_level = "Low"
                prediction_text = f"Low Risk: {risk_percent}% probability of flood."

            context['prediction_text'] = prediction_text
            # Pass back input data ONLY IF needed to refill form on error (optional)
            # context['input_data'] = input_data # Usually don't need to pass back on success

        except Exception as e:
            # General error handling
            print(f"Prediction Error: {e}")
            import traceback
            traceback.print_exc() # Print full traceback to console for debugging
            context['prediction_text'] = f"An unexpected error occurred making the prediction."

    elif MODEL is None or not MODEL_COLUMNS:
         context['prediction_text'] = "Error: Model not loaded. Check server logs."
    else:
        # Handle GET requests - show the form without a prediction
        context['prediction_text'] = "" # No prediction text on initial load

    # Always render the index page, passing the context (which includes prediction_text or errors)
    return render(request, 'predictor_app/index.html', context)
