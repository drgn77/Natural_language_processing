## Project Overview

This project performs sentiment analysis on restaurant reviews using a Naive Bayes classifier.  
The model predicts whether a review is **positive** or **negative** based on its text content.

## Dataset

- File: `data/Restaurant_Reviews.tsv`
- Format: tab-separated (`\t`)
- Columns:
  - `Review` – text of the review
  - `Liked` – label (1 = positive, 0 = negative)

## Text Preprocessing

For each review:

- Remove non-letter characters using regular expressions.
- Convert all text to lowercase.
- Tokenize the review into individual words.
- Remove English stopwords from NLTK, **keeping the word "not"** to preserve sentiment.
- Apply **Porter stemming** to reduce words to their base form (e.g. *"loved"* → *"love"*).
- Rejoin the cleaned tokens into a single string and build a `corpus`.

## Feature Extraction (Bag of Words)

- Use `CountVectorizer(max_features=1500)` to create a Bag-of-Words representation.
- Each review is converted into a vector of word counts.
- `X` contains the features, `y` contains the labels (0/1).

## Model

- Split the data into training and test sets (`test_size=0.2`, `random_state=42`).
- Train a **Gaussian Naive Bayes** classifier on the training set.
- Predict labels for the test set.

## Evaluation

- Compute:
  - **Confusion matrix** using `confusion_matrix`.
  - **Accuracy** using `accuracy_score`.
- Visualize the confusion matrix as a heatmap using `ConfusionMatrixDisplay` from scikit-learn and Matplotlib.

