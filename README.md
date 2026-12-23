# RestoIQ
Restaurant Rating Prediction and Recommendation System using Machine Learning.
# 🍽️ RestoIQ – Restaurant Rating Prediction & Recommendation System

RestoIQ is a Machine Learning-based web application that predicts restaurant dining ratings and helps users explore highly rated restaurants in Bangalore and Pune.

The application uses a trained Random Forest model to estimate restaurant ratings based on factors such as city, category, locality, pricing, and dining review count.

## 🚀 Features

- **Rating Prediction:** Predict restaurant dining ratings using Machine Learning.
- **Restaurant Discovery:** Explore restaurants from Bangalore and Pune.
- **Category Filtering:** Filter restaurants by their category.
- **Locality Search:** Find restaurants based on their location.
- **City Insights:** View city-wise restaurant statistics and rating trends.
- **Prediction History:** View and download previous prediction results as a CSV file.

## 🧠 Machine Learning

Three Machine Learning algorithms were evaluated:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

**Best Performing Model:** Random Forest Regressor

### Model Performance

| Evaluation Metric | Score |
|---|---:|
| MAE | 0.1705 |
| RMSE | 0.2126 |
| R² Score | 0.6221 |

The Random Forest model was selected based on its performance during model evaluation.

## 🛠️ Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Joblib
- HTML & CSS

## 📂 Project Structure

```text
RestoIQ/
│
├── app.py
├── style.css
├── model_training.py
├── data_analysis.py
├── data_preprocessing.py
├── data_quality.py
├── data_visualization.py
├── feature_engineering.py
│
├── Bangalore_Restaurants.csv
├── Pune_Restaurants.csv
├── cleaned_restaurants.csv
│
├── best_restaurant_model.pkl
├── requirements.txt
├── README.md
└── food_banner.jpg
```

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/buildwith-mounika/RestoIQ.git
```

### 2. Navigate to the Project Folder

```bash
cd RestoIQ
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## 📊 Dataset

The project uses restaurant datasets from:

- Bangalore
- Pune

The cleaned dataset contains restaurant information such as:

- Restaurant Name
- City
- Category
- Locality
- Pricing for Two
- Dining Review Count
- Dining Rating

## 🎯 Project Objective

The main objective of RestoIQ is to demonstrate how Machine Learning can be used to estimate restaurant dining ratings and explore restaurant data through an interactive web application.

## 👩‍💻 Developed By

**V Mounika**

B.Sc Computer Science | MCA

GitHub: https://github.com/buildwith-mounika

---

⭐ If you find this project interesting, feel free to star the repository!
