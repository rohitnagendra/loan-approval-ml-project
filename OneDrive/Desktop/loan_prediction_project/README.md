#  AI Loan Approval Prediction System

An end to end machine learning project that predicts loan approval using applicant financial data.

##  Features
- Data preprocessing and cleaning
- Feature scaling
- Model training (Logistic Regression, Random Forest, XGBoost)
- Hyperparameter tuning (GridSearchCV)
- Model evaluation (Accuracy, Precision, Recall, F1-score)
- Streamlit web app for real-time predictions
- Data visualization (EDA)

## Tech Stack
- Python
- Scikit-learn
- XGBoost
- Pandas, NumPy
- Streamlit
- Matplotlib, Seaborn

##  Run Locally


pip install -r requirements.txt
python train.py
streamlit run app.py

##  Limitations

- The dataset used is small, which may affect the accuracy and generalization of the model  
- Only a few features (income, loan amount, credit history) are considered, while real-world decisions involve more factors  
- The system does not provide detailed explanations for predictions  
- The project is built for learning purposes and is not suitable for real financial decision-making  
 
 ## Future work

- Use a larger and more realistic dataset to improve model accuracy  
- Include additional features like employment status, credit score, etc.  
- Try more advanced models such as LightGBM or deep learning approaches  
- Analyze which features impact the prediction the most  
- Deploy the project online so it can be accessed by others  
- Improve the user interface for a better experience  
- Add proper validation for user inputs in the app  
