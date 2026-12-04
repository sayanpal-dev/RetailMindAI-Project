# RetailMind-AI: End-to-End Retail Intelligence System

RetailMind-AI is an incremental Artificial Intelligence and Machine Learning project that evolves through daily implementations of new AI capabilities.

The project explores how Machine Learning, Deep Learning, Computer Vision, Natural Language Processing, Generative AI, Retrieval-Augmented Generation (RAG), and Agentic AI can solve real-world retail problems.

Each day introduces a new functionality while maintaining continuity with previous implementations.

## Project Objectives

- Predict customer churn using Machine Learning and Neural Networks.
- Classify retail products using CNNs and Transfer Learning.
- Explain model predictions using Explainable AI.
- Forecast product demand using LSTM and Attention.
- Analyze customer reviews using NLP and Transformers.
- Generate AI-powered marketing content.
- Build intelligent customer support using RAG.
- Develop autonomous retail assistants using LangChain and LangGraph.

---

## Technology Stack

| Category | Technologies |
|----------|-------------|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, Keras, PyTorch |
| Computer Vision | CNN, ResNet50, Grad-CAM, VAE |
| Forecasting | LSTM, Seq2Seq, Attention |
| NLP | NLTK, TF-IDF, DistilBERT |
| Generative AI | Google Gemini, Stable Diffusion |
| Embeddings | Sentence Transformers |
| Vector Database | ChromaDB |
| RAG | LangChain, BM25, RRF, Cross-Encoder |
| Evaluation | Scikit-learn, RAGAS |
| Agentic AI | LangChain Tools, LangGraph |
| Development | VS Code, Jupyter Notebook, GitHub |

---

## Project Structure

```text
RetailMind-AI/
│
├── data/
│   └── Datasets and supporting files
│
├── src/
│   └── Python implementations
│
├── notebooks/
│   └── Jupyter notebooks
│
├── models/
│   └── Trained models and vector databases
│
├── reports/
│   └── Evaluation metrics and generated outputs
│
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

### Development Approach

Each project increment generally includes:

1. Python implementation in `src/`.
2. Jupyter notebook in `notebooks/`.
3. Model artifacts in `models/`, where applicable.
4. Evaluation results or generated outputs in `reports/`.
5. Integration with previous functionality when required.

Some notebooks independently execute the functionality, while others inspect previously generated reports.

Datasets and large trained models are excluded from the repository.

---

# Project Development

## Phase 1: Customer Churn Prediction

### Day 1: Logistic Regression Baseline

**Objective:** Predict whether a customer is likely to leave.

**Implementation:**
- Loaded the Telco Customer Churn dataset.
- Handled missing values.
- Applied One-Hot Encoding and StandardScaler.
- Trained Logistic Regression.
- Evaluated classification performance.

**Results:**
- Accuracy: 73.81%
- Recall: 78.34%
- ROC-AUC: 0.841

**Source:** `src/train.py`

### Day 2: Classical ML Model Comparison

**Objective:** Compare classification algorithms for customer churn prediction.

**Implementation:**
- Trained Decision Tree, Random Forest, and SVM.
- Applied stratified cross-validation.
- Compared classification metrics.
- Selected the model with the highest cross-validation recall.

**Results:**
- Decision Tree accuracy: 72.82%
- Random Forest accuracy: 78.14%
- SVM accuracy: 74.38%
- Best CV recall: SVM, 77.93%

**Source:** `src/model_comparison.py`

### Day 3: Hyperparameter Optimization

**Objective:** Improve churn prediction through hyperparameter tuning.

**Implementation:**
- Applied GridSearchCV.
- Tuned Decision Tree, Random Forest, and SVM.
- Generated learning curves.
- Selected the best model using cross-validation recall.

**Results:**
- Best CV recall: 81.74%
- Selected model: Tuned RBF SVM
- Test accuracy: 72.39%
- Test recall: 80.48%

**Source:** `src/hyperparameter_tuning.py`

### Day 4: Feature Engineering and Random Forest

**Objective:** Improve churn prediction using engineered customer features.

**Implementation:**
- Created tenure groups.
- Calculated average monthly charges.
- Added contract and payment indicators.
- Applied SelectKBest feature selection.
- Trained a Random Forest classifier.

**Results:**
- Accuracy: 77.36%
- Recall: 62.30%

**Source:** `src/day4_ensemble.py`

### Day 5: Artificial Neural Network

**Objective:** Compare Deep Learning with classical Machine Learning.

**Implementation:**
- Built a Keras ANN.
- Used ReLU and Sigmoid activations.
- Applied binary cross-entropy.
- Implemented early stopping.
- Compared ANN with Random Forest.

**Results:**
- ANN accuracy: 79.42%
- Random Forest accuracy: 77.36%
- ANN recall: 55.88%

**Source:** `src/day5_ann.py`

**Observation:** ANN improved accuracy, but Random Forest achieved higher churn recall.

---

## Phase 2: Computer Vision

### Day 6: CNN Image Classification

**Objective:** Classify clothing images and retail product categories.

**Implementation:**
- Trained CNN on Fashion-MNIST.
- Developed a separate CNN for retail catalog images.
- Applied convolution, pooling, and dropout.
- Evaluated models using accuracy and confusion matrices.

**Results:**
- Fashion-MNIST accuracy: 91.42%
- Product catalog accuracy: 66.88%

**Source:** `src/day6_cnn.py`

### Day 7: Transfer Learning with ResNet50

**Objective:** Improve product classification using pretrained neural networks.

**Implementation:**
- Loaded ImageNet-pretrained ResNet50.
- Trained a custom classification head.
- Fine-tuned selected backbone layers.
- Compared results against Day 6 CNN.

**Results:**
- CNN accuracy: 66.88%
- ResNet50 accuracy: 92.93%
- Improvement: 26.06 percentage points

**Source:** `src/day7_transfer_learning.py`

### Day 8: Explainable AI with Grad-CAM

**Objective:** Explain product classification predictions.

**Implementation:**
- Reused the Day 7 ResNet50 model.
- Extracted convolutional feature maps.
- Calculated gradients using TensorFlow.
- Generated Grad-CAM heatmaps.
- Visualized influential image regions.

**Output:** Grad-CAM image overlays.

**Source:** `src/day8_explainable_vision.py`

---

## Phase 3: Demand Forecasting

### Day 9: LSTM Demand Forecasting

**Objective:** Predict next-day product demand.

**Implementation:**
- Processed historical store-item sales.
- Created 28-day sliding windows.
- Applied chronological data splitting.
- Trained an LSTM forecasting model.
- Generated next-day predictions.

**Results:**
- Store-item series: 500
- Test windows: 183,000
- MAE: 6.70
- RMSE: 8.83

**Source:** `src/day9_demand_forecasting.py`

### Day 10: Seq2Seq Forecasting with Attention

**Objective:** Forecast product demand for seven days.

**Implementation:**
- Built an LSTM encoder-decoder.
- Implemented an attention mechanism.
- Generated seven-day forecasts.
- Compared results with Day 9.
- Visualized attention weights.

**Results:**
- Test windows: 8,640
- Seven-day MAE: 8.72
- Seven-day RMSE: 11.57
- Day 9 one-day MAE: 6.62
- Day 10 one-day MAE: 9.11

**Source:** `src/day10_seq2seq_attention.py`

**Observation:** Day 10 introduced multi-step forecasting, although its one-day prediction error was higher than Day 9.

---

## Phase 4: Generative Computer Vision

### Day 11: Variational Autoencoder

**Objective:** Explore synthetic image generation for underrepresented product categories.

**Implementation:**
- Built a convolutional VAE.
- Trained on a subset of the Free Items category.
- Generated synthetic product images.
- Evaluated candidate quality before augmentation.

**Results:**
- Generated images were blurry.
- Approved images: 0
- Classifier accuracy improvement: Not measured

**Source:** `src/day11_vae_augmentation.py`

**Observation:** Synthetic images require quality validation before being used for training.

---

## Phase 5: Natural Language Processing

### Day 12: Customer Review Sentiment Analysis

**Objective:** Classify customer reviews as positive or negative.

**Implementation:**
- Processed Amazon reviews using NLTK.
- Applied tokenization and stopword removal.
- Generated TF-IDF features.
- Trained Logistic Regression.
- Extracted informative sentiment terms.

**Results:**
- Training reviews: 4,800
- Testing reviews: 1,200
- Accuracy: 87.50%

**Source:** `src/day12_review_sentiment.py`

### Day 13: DistilBERT Text Intelligence

**Objective:** Improve sentiment classification and explore support-ticket routing.

**Implementation:**
- Fine-tuned DistilBERT for sentiment classification.
- Compared performance with the TF-IDF baseline.
- Developed a separate support-ticket routing classifier.
- Evaluated classification metrics.

**Results:**
- Sentiment accuracy: 91.67%
- Sentiment macro F1: 91.67%
- Ticket-routing accuracy: 33.65%
- Ticket-routing macro F1: 29.84%

**Source:** `src/day13_bert_text_intelligence.py`

**Observation:** The ticket-routing model uses keyword-derived weak labels and requires further development before real-world deployment.

---

## Phase 6: Generative AI and Multimodal Applications

### Day 14: Gemini-Powered Retail Assistant

**Objective:** Summarize customer feedback and answer retail support questions.

**Implementation:**
- Integrated Google Gemini API.
- Summarized 80 Amazon reviews.
- Identified common customer feedback themes.
- Answered questions using supplied store information.
- Added instructions to avoid unsupported responses.

**Output:** `reports/day14_review_summaries.json`

**Source:** `src/day14_llm_assistant.py`

### Day 15: AI Marketing Image Generation

**Objective:** Generate retail marketing images using text prompts.

**Implementation:**
- Integrated Stable Diffusion.
- Created product photography prompts.
- Configured GPU/CPU execution.
- Implemented image generation and saving.

**Expected output:** `reports/day15_marketing/tote.png`

**Source:** `src/day15_marketing_imagery.py`

**Status:** The supplied notebook encountered a missing PyTorch dependency. Successful generation was not confirmed.

### Day 16: Product Image Variations and Video

**Objective:** Generate product-image variations and promotional videos.

**Implementation:**
- Used Stable Diffusion image-to-image generation.
- Generated two product variations.
- Applied image blending.
- Implemented MP4 video generation using ImageIO.

**Expected outputs:**
- `variation_1.png`
- `variation_2.png`
- `promo_clip.mp4`

**Source:** `src/day16_image_variations_video.py`

**Status:** Implementation available; successful notebook execution was not confirmed.

### Day 17: Multimodal Product Search and Voice

**Objective:** Enable product discovery using text, images, and speech.

**Implementation:**
- Integrated Gemini multimodal capabilities.
- Processed product names and images.
- Implemented text-based product matching.
- Implemented image similarity search.
- Generated spoken product descriptions.

**Expected output:** `reports/day17_voice_reply.wav`

**Source:** `src/day17_voice_multimodal_search.py`

**Status:** Implementation available; successful notebook execution was not confirmed.

---

## Phase 7: Retrieval-Augmented Generation

### Day 18: Retail Knowledge Base

**Objective:** Build a searchable knowledge base for retail products and policies.

**Implementation:**
- Extracted information from 200 catalog products.
- Included store policy information.
- Applied RecursiveCharacterTextSplitter.
- Generated embeddings using `all-MiniLM-L6-v2`.
- Stored embeddings in ChromaDB.
- Implemented semantic similarity search.

**Output:** `models/day18_chroma/`

**Source:** `src/day18_rag_knowledge_base.py`

### Day 19: RAG Customer Support Assistant

**Objective:** Generate responses grounded in retrieved retail information.

**Implementation:**
- Connected Gemini with ChromaDB.
- Retrieved the top three relevant passages.
- Built grounded prompts using LangChain.
- Added passage citations.
- Implemented fallback responses for missing information.

**Source:** `src/day19_rag_assistant.py`

**Observation:** Retrieval allows the assistant to reference product and policy information instead of relying only on the language model's internal knowledge.

---

## Phase 8: Advanced RAG and Agentic AI

### Day 20: Hybrid Retrieval and RAG Evaluation

**Objective:** Improve retrieval quality and introduce RAG evaluation.

**Implementation:**
- Combined BM25 and vector retrieval.
- Applied Reciprocal Rank Fusion.
- Implemented cross-encoder reranking.
- Integrated Gemini for grounded answers.
- Added RAGAS evaluation using faithfulness and answer relevancy.

**Source:** `src/day20_advanced_rag.py`

**Status:** Evaluation functionality is implemented, but the comparison has not been executed. No winning configuration has been selected.

### Day 21: Tool-Calling Retail Agent

**Objective:** Develop an intelligent retail assistant capable of executing tools.

**Implementation:**
- Integrated Gemini function calling.
- Implemented historical order lookup.
- Developed product lookup functionality.
- Connected the agent to the RAG knowledge base.
- Added multi-tool execution and error handling.

**Tools:**
1. `order_status`
2. `inventory`
3. `knowledge_base`

**Source:** `src/day21_retail_agent.py`

**Limitation:** Historical transaction data does not provide live inventory or shipping status.

### Day 22: Multi-Agent Orchestration with LangGraph

**Objective:** Coordinate specialized retail agents using a supervisor architecture.

**Implementation:**
- Built a LangGraph StateGraph.
- Implemented supervisor-based routing.
- Created support, order, and inventory specialist nodes.
- Maintained shared workflow state.
- Added bounded execution and error handling.
- Combined specialist outputs into final responses.

**Architecture:**
- Supervisor: Selects the appropriate specialist.
- Support Agent: Retrieves product and policy information.
- Order Agent: Looks up historical transactions.
- Inventory Agent: Searches historical product records.
- Final Node: Combines specialist results.

**Source:** `src/day22_multi_agent.py`

**Status:** The workflow implementation is available but has not been evaluated on real customer-support cases.

---

# Setup and Installation

## 1. Clone the Repository

```powershell
git clone <repository-url>
cd RetailMind-AI
```

## 2. Create a Virtual Environment

```powershell
python -m venv .venv
```

Activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

## 3. Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

## 4. Configure Gemini

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_api_key
GEMINI_MODEL=gemini-2.5-flash
GEMINI_TTS_MODEL=gemini-2.5-flash-preview-tts
```

Keep `.env` private and exclude it from GitHub.

## 5. Required Datasets

| Dataset | Purpose |
|---------|---------|
| Telco Customer Churn | Customer churn prediction |
| Fashion-MNIST | Clothing classification |
| Fashion Product Images Small | Product classification and image intelligence |
| Store Item Demand Forecasting | Demand forecasting |
| Amazon Polarity | Review sentiment and summarization |
| Online Retail II | Historical order and product lookup |

### Dataset Sources

- [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- [Fashion Product Images Small](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small)
- [Store Item Demand Forecasting](https://www.kaggle.com/competitions/demand-forecasting-kernels-only)
- [Amazon Polarity](https://huggingface.co/datasets/amazon_polarity)
- [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii)

---

# Running the Project

### Run the Customer Churn Pipeline

```powershell
python -m src.run_pipeline
```

### Build the RAG Knowledge Base

```powershell
python src/day18_rag_knowledge_base.py
```

### Run the RAG Assistant

```powershell
python src/day19_rag_assistant.py
```

### Run Advanced RAG

```powershell
python src/day20_advanced_rag.py --question "What is the return policy?"
```

### Run the Retail Agent

```powershell
python src/day21_retail_agent.py --data data/online_retail_II.xlsx --question "Find invoice 489434"
```

### Run Multi-Agent Orchestration

```powershell
python src/day22_multi_agent.py --data data/online_retail_II.xlsx --question "Find invoice 489434 and look up WHITE HANGING HEART"
```

Some implementations depend on models, datasets, or knowledge bases generated during previous days.

---

# Project Summary

RetailMind-AI demonstrates the incremental development of an AI-powered retail intelligence system.

The project has progressed through:

1. Classical Machine Learning
2. Deep Learning
3. Computer Vision
4. Time-Series Forecasting
5. Natural Language Processing
6. Generative AI
7. Retrieval-Augmented Generation
8. Agentic AI and Multi-Agent Orchestration

The project emphasizes practical implementation, experimentation, model evaluation, and integration of different AI technologies.

Reported results are based on saved evaluation artifacts. Some notebooks demonstrate existing results rather than independently retraining models, and some workflows remain unexecuted or unevaluated.

---

# Continued Development

Additional daily increments will extend the existing RetailMind-AI system with new capabilities and improvements.

Each new day will be documented below with its objective, implementation, results, and source file.

---
