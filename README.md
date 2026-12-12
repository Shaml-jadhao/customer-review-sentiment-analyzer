## customer-review-sentiment-analyzer
An end-to-end Machine Learning application that analyzes customer reviews and classifies sentiment using TF-IDF and Linear Support Vector Machine.

## Project Overview

The Customer Review Sentiment Analyzer processes customer reviews and predicts their sentiment using a trained machine learning model. The application provides an interactive interface built with Streamlit, allowing users to upload review data in CSV format, view sentiment analysis results, and download the processed results.

## Features

- **CSV File Upload:** Upload customer review data for analysis.
- **Sentiment Classification:** Predict sentiment using a trained Linear SVM model.
- **Text Vectorization:** Convert textual reviews into numerical features using TF-IDF.
- **Results Visualization:** Display processed review data in a tabular format.
- **Download Results:** Export sentiment analysis results as a CSV file.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Streamlit | Interactive web application |
| Scikit-learn | Machine Learning and TF-IDF |
| Linear SVM | Sentiment classification |
| Joblib | Loading trained model files |
| Pandas | Data processing |

## Project Structure

```text
Customer-Review-Sentiment-Analyzer/
│
├── app.py
├── requirements.txt
├── .gitignore
│
└── models/
    ├── linear_svm_model.pkl
    └── tfidf_vectorizer.pkl
```

## Installation and Setup

**1. Clone the repository**

```bash
 git clone https://github.com/Shamli-jadhao/customer-review-sentiment-analyzer.git
```

**2. Navigate to the project directory**

```bash
cd customer-review-sentiment-analyzer
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the application**

```bash
streamlit run app.py
```

The application will open in your local browser.

## Machine Learning Workflow

1. Customer reviews are provided through a CSV file.
2. The TF-IDF vectorizer transforms text into numerical features.
3. The trained Linear SVM model predicts the sentiment.
4. The application displays the processed results.
5. Users can download the results in CSV format.

## Author

**Shamli Jadhao**

Mechanical Engineering Student | Aspiring AI/ML Engineer

[GitHub Profile](https://github.com/Shaml-jadhao/Shamli-jadhao)
