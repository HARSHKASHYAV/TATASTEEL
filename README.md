 

# Steel Industry Load Prediction

A comprehensive machine learning application for predicting steel industry load types (Light, Medium, Maximum) using multiple classification models with an interactive Streamlit web interface.

---

## 🚀 Features

- **Multiple ML Models**: Logistic Regression, Random Forest, XGBoost, SVM, Gradient Boosting  
- **Interactive Web Interface**: Built with Streamlit for easy use and visualization  
- **Comprehensive Analysis**: EDA, model comparison, feature importance, confusion matrices  
- **Real-time Predictions**: Make predictions with custom input values  
- **Model Persistence**: Save and load trained models  
- **Data Validation**: Automatic data format validation and preprocessing  

---

## 📦 Installation

### 1. Clone the repository

```bash
git clone <repository-url>
cd steel_load_prediction
Replace <repository-url> with your actual GitHub repo link.

2. Install required packages
bash
Copy code
pip install -r requirements.txt
3. Create necessary directories (if not already present)
bash
Copy code
mkdir models data
🧠 Usage
1. Prepare your data
Place your dataset file Steel_industry_data.csv inside the data/ folder.

2. Run the application
bash
Copy code
streamlit run app.py
If streamlit is not recognized, try:

bash
Copy code
python -m streamlit run app.py
3. Navigate through the app
Data Overview: Upload and explore your dataset

Data Preprocessing: Configure and apply preprocessing steps

Model Training: Train multiple machine learning models

Model Comparison: Compare accuracy and other metrics

Make Predictions: Input custom values for predictions

Model Analysis: Explore confusion matrix, feature importance, etc.

📊 Data Format
Your CSV file should contain the following columns:

Column Name	Description
date	Timestamp (optional, removed)
Usage_kWh	Energy usage in kWh
Lagging_Current_Reactive.Power_kVarh	Lagging reactive power
Leading_Current_Reactive_Power_kVarh	Leading reactive power
CO2(tCO2)	CO2 emissions
Lagging_Current_Power_Factor	Lagging power factor
Leading_Current_Power_Factor	Leading power factor
NSM	NSM value
WeekStatus	Weekday or Weekend
Day_of_week	Day of the week
Load_Type	Target (Light_Load, etc.)

🤖 Model Performance
The following models are implemented and compared:

Logistic Regression – A simple linear model

Random Forest – Ensemble model using bagging

XGBoost – Efficient gradient boosting model

Support Vector Machine (SVM) – RBF kernel for non-linear separation

Gradient Boosting – Sequential ensemble technique

📈 Evaluation Metrics
Accuracy: Correct predictions / total predictions

Precision: TP / (TP + FP)

Recall: TP / (TP + FN)

F1 Score: Harmonic mean of precision and recall

Cross-Validation: To ensure model stability and generalization

🙌 Contributing
Contributions are welcome! You can help by:

Adding more ML/DL models

Improving UI/UX

Adding new metrics or visualizations

Enhancing preprocessing steps or automation

To contribute:

Fork the repo

Create a new branch

Make your changes

Submit a pull request

📝 License
This project is licensed under the MIT License — feel free to use and modify it as needed.

🔧 Setup Instructions (Summary)
bash
Copy code
# Step 1: Create folder structure
mkdir steel_load_prediction
cd steel_load_prediction
mkdir models data

# Step 2: Save code files (app.py, model_training.py, etc.)

# Step 3: Install dependencies
pip install -r requirements.txt

# Step 4: Add dataset
# Place Steel_industry_data.csv in the data/ folder

# Step 5: Run the Streamlit app
streamlit run app.py
Happy Predicting! 🏭📊⚙️

yaml
Copy code

---

### ✅ Tips:
- Save this as `README.md` in the root of your project.
- Replace `<repository-url>` with your actual GitHub repo if publishing.
- If you want to add badges (like Python version, license, etc.), I can generate those too.

Let me know if you need help formatting it for GitHub, or if you’d like a sample screenshot section a
