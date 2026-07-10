# Comment Toxicity Classification

A deep learning model that classifies text comments as toxic or non-toxic, built with TensorFlow/Keras and deployed with an interactive Gradio demo.

## 📌 Overview

This project uses natural language processing and a neural network to detect toxicity in online comments. It's trained on the Jigsaw Toxic Comment Classification dataset and can flag comments across multiple categories: toxic, severe toxic, obscene, threat, insult, and identity hate.

## 📊 Dataset

- **Source:** [Jigsaw Toxic Comment Classification Challenge](https://www.kaggle.com/competitions/jigsaw-toxic-comment-classification-challenge/data) (Kaggle)
- **Files used:** `train.csv`, `test.csv`, `test_labels.csv`
- **Note:** Due to file size limits, the dataset is not included in this repo. Download it directly from Kaggle and place it in a `data/` folder before running the notebook.

## 🧠 Model Architecture

```
Input Text
   ↓
Text Vectorization (Tokenization + Padding)
   ↓
Embedding Layer
   ↓
Global Average Pooling 1D
   ↓
Dense Layer (Sigmoid Activation)
   ↓
Toxicity Prediction
```

## ⚙️ Tech Stack

- Python
- TensorFlow / Keras
- Pandas & NumPy
- Scikit-learn
- Gradio (for the web demo)

## 🚀 How to Run

1. Clone this repository
   ```bash
   git clone https://github.com/Nimnabeverly/Comment-Toxicity-Classifier.git
   cd Comment-Toxicity-Classifier
   ```

2. Install dependencies
   ```bash
   pip install -r requirements.txt
   ```

3. Download the dataset from Kaggle and place the CSV files in a `data/` folder.

4. Open and run the notebook
   ```bash
   jupyter notebook Toxicity.ipynb
   ```

5. Launch the Gradio demo (after training or loading a saved model)
   ```bash
   python app.py
   ```

## 📈 Results

- Trained for multiple epochs with binary cross-entropy loss
- Evaluated using accuracy and validation loss on a held-out validation split
- *(Update this section with your actual metrics once you've trained the model.)*

## 🖥️ Demo

The Gradio interface allows you to type in any comment and instantly get a toxicity prediction score.

## 📂 Project Structure

```
Comment-Toxicity-Classifier/
├── README.md
├── requirements.txt
├── Toxicity.ipynb
├── app.py
└── data/              # (not included - download from Kaggle)
```

## 🔮 Future Improvements

- Use pre-trained embeddings (GloVe/Word2Vec) or a transformer-based model (BERT) for better accuracy
- Add multi-label classification support for all six toxicity categories
- Deploy as a public web app (Hugging Face Spaces / Streamlit Cloud)

## 📄 License

This project is open source and available under the MIT License.
