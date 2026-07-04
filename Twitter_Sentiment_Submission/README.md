# Twitter Sentiment Analysis using BERT

This repository contains a PyQt-based desktop application that uses a custom-trained Hugging Face BERT model to classify the sentiment of tweets as Positive or Negative.

## Files Included
* `train_bert.ipynb`: The Jupyter notebook used to preprocess data and train the BERT model.
* `app.py`: The PyQt GUI application for making predictions.
* `requirements.txt`: Dependencies required to run the application.

## How to Run the Application
1. Install the dependencies: `pip install -r requirements.txt`
2. Download the trained BERT model from this link: https://drive.google.com/file/d/1SMCL_Igb_ssTmbSVl9s3pq4uYx68et9U/view?usp=sharing
3. Extract the model folder into the project directory.
4. Run the application: `python app.py`
5. Click "Load BERT Model" and select the extracted folder.
6. Click "Load Dataset CSV" to load test data, or use the bottom text bar to type a custom sentence!