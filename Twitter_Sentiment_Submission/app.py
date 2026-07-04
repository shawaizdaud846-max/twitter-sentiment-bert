import sys
import os
import json
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import BertTokenizer, BertForSequenceClassification
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QPushButton, QLabel, QFileDialog,
                             QTableWidget, QTableWidgetItem, QLineEdit, QHeaderView)
from PyQt5.QtCore import Qt


class SentimentApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Twitter Sentiment Analysis - BERT")
        self.setGeometry(100, 100, 900, 600)

        self.model = None
        self.tokenizer = None
        self.labels_dict = {}
        self.df = None

        self.initUI()

    def initUI(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QVBoxLayout()

        # --- Top Buttons Layout ---
        top_layout = QHBoxLayout()

        self.btn_load_data = QPushButton("Load Dataset CSV")
        self.btn_load_data.clicked.connect(self.load_dataset)

        self.btn_load_model = QPushButton("Load BERT Model")
        self.btn_load_model.clicked.connect(self.load_model)

        self.status_label = QLabel("Model Status: Not Loaded")
        self.status_label.setStyleSheet("color: red; font-weight: bold;")

        top_layout.addWidget(self.btn_load_data)
        top_layout.addWidget(self.btn_load_model)
        top_layout.addStretch()
        top_layout.addWidget(self.status_label)

        main_layout.addLayout(top_layout)

        # --- Middle Layout (Table and Prediction Panel) ---
        middle_layout = QHBoxLayout()

        # Table for Tweets
        self.table = QTableWidget()
        self.table.setColumnCount(3)
        self.table.setHorizontalHeaderLabels(["#", "Tweet Text", "Actual"])
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.cellClicked.connect(self.on_table_click)
        middle_layout.addWidget(self.table, stretch=2)

        # Prediction Panel
        pred_layout = QVBoxLayout()

        self.lbl_selected_text = QLabel("Selected Sentence:\nNone")
        self.lbl_selected_text.setWordWrap(True)
        self.lbl_selected_text.setMinimumHeight(80)

        self.lbl_prediction = QLabel("Predicted Sentiment: --")
        self.lbl_prediction.setStyleSheet("font-size: 16px; font-weight: bold;")

        self.lbl_confidence = QLabel("Confidence: --")

        pred_layout.addWidget(self.lbl_selected_text)
        pred_layout.addWidget(self.lbl_prediction)
        pred_layout.addWidget(self.lbl_confidence)
        pred_layout.addStretch()

        middle_layout.addLayout(pred_layout, stretch=1)
        main_layout.addLayout(middle_layout)

        # --- Bottom Layout (Manual Input) ---
        bottom_layout = QHBoxLayout()
        self.input_text = QLineEdit()
        self.input_text.setPlaceholderText("Type a new sentence here...")

        self.btn_predict = QPushButton("Predict")
        self.btn_predict.clicked.connect(self.on_manual_predict)

        bottom_layout.addWidget(self.input_text)
        bottom_layout.addWidget(self.btn_predict)

        main_layout.addLayout(bottom_layout)

        main_widget.setLayout(main_layout)

    def load_dataset(self):
        options = QFileDialog.Options()
        file_name, _ = QFileDialog.getOpenFileName(self, "Open Dataset CSV", "", "CSV Files (*.csv)", options=options)
        if file_name:
            try:
                self.df = pd.read_csv(file_name)
                self.populate_table()
            except Exception as e:
                self.status_label.setText(f"Error loading CSV: {str(e)}")

    def populate_table(self):
        if self.df is None:
            return

        print("CSV Columns found:", self.df.columns.tolist())

        # Updated to match your specific CSV headers
        text_column_name = 'sentence'
        label_column_name = 'sentiment'

        if text_column_name in self.df.columns:
            has_label = label_column_name in self.df.columns
            self.table.setRowCount(len(self.df))
            for row, item in self.df.iterrows():
                self.table.setItem(row, 0, QTableWidgetItem(str(row + 1)))
                self.table.setItem(row, 1, QTableWidgetItem(str(item[text_column_name])))
                actual_label = str(item[label_column_name]) if has_label else "Unknown"
                self.table.setItem(row, 2, QTableWidgetItem(actual_label))

            # Clear the error message if it loads successfully
            self.status_label.setText("Dataset Loaded Successfully!")
            self.status_label.setStyleSheet("color: green; font-weight: bold;")
        else:
            self.status_label.setText(f"Error: Could not find a column named '{text_column_name}'")
            self.status_label.setStyleSheet("color: orange; font-weight: bold;")

    def load_model(self):
        options = QFileDialog.Options()
        folder_name = QFileDialog.getExistingDirectory(self, "Select Saved BERT Model Folder", options=options)
        if folder_name:
            try:
                self.tokenizer = BertTokenizer.from_pretrained(folder_name)
                self.model = BertForSequenceClassification.from_pretrained(folder_name)
                self.model.eval()  # Set to evaluation mode

                # Load custom label mapping if it exists
                mapping_path = os.path.join(folder_name, 'label_mapping.json')
                if os.path.exists(mapping_path):
                    with open(mapping_path, 'r') as f:
                        # Convert string keys back to integers
                        loaded_dict = json.load(f)
                        self.labels_dict = {int(k): v for k, v in loaded_dict.items()}
                else:
                    self.labels_dict = {0: 'Negative', 1: 'Positive' }  # Fallback

                self.status_label.setText(f"Model Status: Loaded from {os.path.basename(folder_name)}")
                self.status_label.setStyleSheet("color: green; font-weight: bold;")
            except Exception as e:
                self.status_label.setText("Error loading model.")
                self.status_label.setStyleSheet("color: red;")
                print(e)

    def predict_sentiment(self, text):
        if not self.model or not self.tokenizer:
            self.lbl_prediction.setText("Error: Load Model First!")
            return

        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)

        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probabilities = F.softmax(logits, dim=-1)
            confidence, predicted_class = torch.max(probabilities, dim=-1)

        predicted_idx = predicted_class.item()
        confidence_val = confidence.item() * 100

        sentiment = self.labels_dict.get(predicted_idx, str(predicted_idx))

        self.lbl_prediction.setText(f"Predicted Sentiment: {sentiment.upper()}")
        self.lbl_confidence.setText(f"Confidence: {confidence_val:.1f}%")

        # Color coding
        if "pos" in sentiment.lower():
            self.lbl_prediction.setStyleSheet("color: green; font-weight: bold; font-size: 16px;")
        elif "neg" in sentiment.lower():
            self.lbl_prediction.setStyleSheet("color: red; font-weight: bold; font-size: 16px;")
        else:
            self.lbl_prediction.setStyleSheet("color: gray; font-weight: bold; font-size: 16px;")

    def on_table_click(self, row, column):
        text_item = self.table.item(row, 1)
        if text_item:
            text = text_item.text()
            self.lbl_selected_text.setText(f"Selected Sentence:\n{text}")
            self.predict_sentiment(text)

    def on_manual_predict(self):
        text = self.input_text.text()
        if text:
            self.lbl_selected_text.setText(f"Selected Sentence:\n{text}")
            self.predict_sentiment(text)


if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = SentimentApp()
    window.show()
    sys.exit(app.exec_())