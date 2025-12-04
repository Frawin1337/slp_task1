# SLP Classification Pipeline - Dokumentation

## 1. Preprocessing

**3 Schritte für alle Audio-Dateien:**

1. **Resampling:** 16 kHz
2. **Silence Trimming:** `top_db=30.0` (librosa)
3. **Peak Normalization:** `-1.0 dBFS`

---

## 2. Feature Extraction

### WavLM Features
- **Extractor:** `microsoft/wavlm-base-plus`
- **Features:** Hidden States aus 3 Layern `[12, 9, 6]`
- **Dimension:** 2304 pro Task (3 × 768)
- **Aggregation:** Mean Pooling über Zeit

### OpenSmile eGeMAPS Features
- **Extractor:** OpenSmile eGeMAPSv02
- **Features:** 88 akustische Features (F0, Jitter, Shimmer, Spectral, Energy)
- **Dimension:** 88 pro Task

### DDK Features
- **Extractor:** Custom DDK Extractor
- **Features:** ~30 Features (Syllable Rate, ISI, Burst Durations, Voicing Ratios, Error Counts)
- **Dimension:** ~30 pro Task
- **Nur für:** Rhythm-Tasks (KA, PA, TA)

---

## 3. Klassifikatoren & Daten

### Transformer Classifier
- **Daten:** WavLM-Embeddings von allen 8 Tasks
- **Input:** Sequenz von 8 Tokens, jeder 2304 dims → nach Projektion 768 dims
- **Architektur:** 
  - Projection: 3×768 → 3×256 → 768
  - CLS Token + 8 Task Tokens → 9 Tokens
  - Transformer: 1 Layer, 4 Heads, FF=512, Dropout=0.1
  - CLS Pooling → Linear Classifier
- **Hyperparameter:**
  - `num_encoder_layers`: 1
  - `num_heads`: 4
  - `feedforward_dim`: 512
  - `dropout`: 0.1
  - `proj_dim`: 256 (pro WavLM-Layer)
  - `wavlm_layers`: [12, 9, 6]
  - `learning_rate`: 0.00005
  - `weight_decay`: 0.001
  - `batch_size`: 16

### XGBoost-DDK Classifier
- **Daten:** DDK-Features von 3 Rhythm-Tasks (KA, PA, TA)
- **Input:** ~90 Features (3 × ~30)
- **Architektur:** Gradient Boosting
- **Hyperparameter:**
  - `n_estimators`: 300
  - `max_depth`: 6
  - `learning_rate`: 0.1
  - `subsample`: 0.8
  - `colsample_bytree`: 0.8
  - `random_state`: 42

### LightGBM-eGeMAPS Classifier
- **Daten:** eGeMAPS-Features von allen 8 Tasks
- **Input:** 704 Features (8 × 88)
- **Architektur:** Gradient Boosting
- **Hyperparameter:**
  - `num_leaves`: 63
  - `learning_rate`: 0.05
  - `min_data_in_leaf`: 20
  - `feature_fraction`: 0.8
  - `random_state`: 42

---

## 4. Ensemble & Grid Search

**Methode:** Weighted Average der Wahrscheinlichkeiten

**Grid Search:**
- **Kandidaten:** `[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]` für jedes Modell
- **Kombinationen:** 7³ = 343
- **Normalisierung:** Gewichtungen werden auf Summe=1.0 normalisiert
- **Optimierung:** Validation F1 Macro wird maximiert
- **Prozess:**
  1. Vorhersagen von allen 3 Modellen auf Validation-Set
  2. Für jede Gewichtungs-Kombination: Weighted Average berechnen
  3. F1 Macro für jede Kombination evaluieren
  4. Beste Gewichtungen auswählen (höchster F1 Macro)

**Finale Vorhersage:**
```
y_proba = w1 * transformer_probs + w2 * xgb_probs + w3 * lgb_probs
y_pred = argmax(y_proba)
```

---

## 5. Trainingsprozess

### Transformer
- **Optimizer:** AdamW (lr=0.00005, weight_decay=0.001)
- **Loss:** Focal Loss (gamma=2.0) mit balanced class weights
- **Early Stopping:** Validation F1 Macro, patience=10
- **Batch Size:** 16
- **Max Epochs:** 100

### XGBoost-DDK
- **Loss:** Cross-Entropy mit balanced sample weights
- **Training:** 300 Bäume, keine Early Stopping

### LightGBM-eGeMAPS
- **Loss:** Cross-Entropy mit balanced sample weights
- **Training:** Bis Konvergenz, keine Early Stopping

---

## 6. Evaluation

**Metriken für jedes Modell (einzeln) und Ensemble:**
- Accuracy
- F1 Macro, F1 Weighted, F1 per Class
- Precision Macro, Recall Macro
- Confusion Matrix

**Prozess:**
- Validation-Set wird durchlaufen
- Vorhersagen und Wahrscheinlichkeiten werden gesammelt
- Metriken werden mit sklearn berechnet
- Ergebnisse werden ausgegeben
