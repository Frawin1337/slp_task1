# Klassifikatoren - Funktionsweise & Training

## 1. Transformer Classifier

### Funktionsweise

**Input-Verarbeitung:**
1. **Feature-Loading:**
   - Pro Teilnehmer werden WavLM-Embeddings von allen 8 Tasks geladen
   - Jeder Task-Token hat 2304 Dimensionen (3 WavLM-Layer × 768)
   - Input-Shape: `(batch_size, 8, 2304)`

2. **Projection Layer:**
   - Reduziert Dimensionalität von 2304 → 768
   - Jeder der 3 WavLM-Layer (768 dims) wird separat projiziert:
     - Layer 12: `Linear(768, 256)`
     - Layer 9: `Linear(768, 256)`
     - Layer 6: `Linear(768, 256)`
   - Projizierte Layer werden konkateniert: `3 × 256 = 768`
   - Output-Shape: `(batch_size, 8, 768)`

3. **CLS Token:**
   - Learned CLS Token wird prepended
   - Shape: `(batch_size, 1, 768)`
   - Sequenz wird zu: `[CLS, A, E, I, O, U, KA, PA, TA]` → 9 Tokens
   - Output-Shape: `(batch_size, 9, 768)`

4. **Positional Encoding:**
   - Learned positional embeddings werden addiert
   - Shape: `(1, 9, 768)`
   - Wird zu jeder Sequenz addiert

5. **Transformer Encoder:**
   - **1 Encoder-Layer** mit:
     - **4 Attention Heads:** Multi-Head Self-Attention
     - **Feedforward Dimension:** 512
     - **Dropout:** 0.1
     - **Activation:** GELU
   - Verarbeitet die 9-Token-Sequenz
   - Output-Shape: `(batch_size, 9, 768)`

6. **CLS Pooling:**
   - Erster Token (CLS) wird extrahiert
   - Repräsentiert die gesamte Sequenz
   - Output-Shape: `(batch_size, 768)`

7. **Classification Head:**
   - Linear Layer: `Linear(768, num_classes)`
   - Output: Logits `(batch_size, num_classes)`

**Forward Pass:**
```
Input (8, 2304) → Projection → (8, 768) → 
CLS Token → (9, 768) → Positional Encoding → 
Transformer → (9, 768) → CLS Pooling → (768) → 
Classifier → (num_classes)
```

### Training-Prozess

**Initialisierung:**
1. Model wird auf Device geladen (GPU/CPU)
2. Class weights werden berechnet:
   - `sklearn.utils.class_weight.compute_class_weight("balanced", ...)`
   - Gewichtet seltene Klassen höher
3. Focal Loss wird initialisiert:
   - `gamma = 2.0`
   - `alpha = class_weights` (aus balanced weighting)
4. AdamW Optimizer:
   - `learning_rate = 0.00005`
   - `weight_decay = 0.001`

**Training-Loop (pro Epoch):**

1. **Training Phase:**
   - Model wird auf `train()` gesetzt
   - Batches werden durchlaufen (Batch-Size: 16)
   - Für jeden Batch:
     - Forward Pass: Features → Logits
     - Loss-Berechnung: Focal Loss mit class weights
     - Backward Pass: Gradienten werden berechnet
     - Optimizer Step: Gewichte werden aktualisiert
   - Train Loss und Accuracy werden gesammelt

2. **Validation Phase:**
   - Model wird auf `eval()` gesetzt
   - Validation-Batches werden durchlaufen
   - Für jeden Batch:
     - Forward Pass (ohne Gradienten)
     - Vorhersagen werden gesammelt
   - **F1 Macro wird berechnet** (für Early Stopping)
   - Val Loss, Accuracy und F1 Macro werden gesammelt

3. **Early Stopping Check:**
   - **Metrik:** Validation F1 Macro
   - **Bedingung:** `val_f1_macro > best_val_f1_macro + min_delta`
   - **Patience:** 10 Epochs ohne Verbesserung
   - Wenn verbessert: Bestes Model-State wird gespeichert
   - Wenn nicht verbessert: Patience-Counter wird erhöht

4. **Checkpoint:**
   - Bestes Model-State wird im Speicher gespeichert
   - Alle 5 Epochs oder bei Verbesserung

**Nach Training:**
- Bestes Model-State wird geladen
- Model wird gespeichert: `models/transformer/best.pt`

**Focal Loss:**
- Formel: `focal_loss = (1 - pt)^gamma * ce_loss`
- `pt` = Wahrscheinlichkeit der korrekten Klasse
- `gamma = 2.0` fokussiert auf schwer zu klassifizierende Samples
- `alpha` = Class weights (balanced)

---

## 2. XGBoost-DDK Classifier

### Funktionsweise

**Input-Verarbeitung:**
1. **Feature-Aggregation:**
   - DDK-Features werden für 3 Rhythm-Tasks geladen: `rhythmKA`, `rhythmPA`, `rhythmTA`
   - Pro Task: ~30 DDK-Features
   - Features werden pro Teilnehmer konkateniert
   - Input-Shape: `(num_participants, ~90)` (3 × 30)

2. **Gradient Boosting:**
   - XGBoost baut sequenziell 300 Decision Trees
   - Jeder Baum versucht, die Fehler der vorherigen Bäume zu korrigieren
   - Finale Vorhersage = Summe aller Baum-Vorhersagen

3. **Output:**
   - Klass-Wahrscheinlichkeiten: `(num_participants, num_classes)`
   - Vorhersagen: `(num_participants,)`

**Tree-Struktur:**
- Jeder Baum hat max. Tiefe 6
- Pro Baum werden 80% der Samples verwendet (subsample=0.8)
- Pro Baum werden 80% der Features verwendet (colsample_bytree=0.8)
- Learning Rate: 0.1 (Shrinkage für jeden Baum)

### Training-Prozess

**Initialisierung:**
1. Class weights werden berechnet (balanced)
2. Sample weights werden zugewiesen:
   - `sample_weights[i] = class_weight[label[i]]`
   - Seltene Klassen erhalten höhere Gewichte

**Training:**
1. XGBoost wird mit `sample_weight` trainiert:
   ```python
   model.fit(X_train, y_train, sample_weight=sample_weights)
   ```
2. 300 Bäume werden sequenziell trainiert
3. Jeder Baum minimiert die gewichtete Cross-Entropy Loss

**Kein Early Stopping:**
- Alle 300 Bäume werden trainiert
- Keine Validierung während Training

**Speicherung:**
- Model wird gespeichert: `models/xgboost_ddk/model.json` (Pickle)

---

## 3. LightGBM-eGeMAPS Classifier

### Funktionsweise

**Input-Verarbeitung:**
1. **Feature-Aggregation:**
   - eGeMAPS-Features werden für alle 8 Tasks geladen
   - Pro Task: 88 eGeMAPS-Features
   - Features werden pro Teilnehmer konkateniert
   - Input-Shape: `(num_participants, 704)` (8 × 88)

2. **Gradient Boosting:**
   - LightGBM baut sequenziell Decision Trees
   - Verwendet Leaf-wise Wachstum (effizienter als Level-wise)
   - Jeder Baum versucht, die Fehler der vorherigen Bäume zu korrigieren
   - Finale Vorhersage = Summe aller Baum-Vorhersagen

3. **Output:**
   - Klass-Wahrscheinlichkeiten: `(num_participants, num_classes)`
   - Vorhersagen: `(num_participants,)`

**Tree-Struktur:**
- Maximale Anzahl Blätter: 63
- Minimale Samples pro Blatt: 20
- Pro Baum werden 80% der Features verwendet (feature_fraction=0.8)
- Learning Rate: 0.05 (Shrinkage für jeden Baum)

### Training-Prozess

**Initialisierung:**
1. Class weights werden berechnet (balanced)
2. Sample weights werden zugewiesen:
   - `sample_weights[i] = class_weight[label[i]]`
   - Seltene Klassen erhalten höhere Gewichte

**Training:**
1. LightGBM wird mit `sample_weight` trainiert:
   ```python
   model.fit(X_train, y_train, sample_weight=sample_weights)
   ```
2. Bäume werden sequenziell trainiert bis Konvergenz
3. Jeder Baum minimiert die gewichtete Cross-Entropy Loss

**Kein Early Stopping:**
- Training läuft bis Konvergenz
- Keine explizite Validierung während Training

**Speicherung:**
- Model wird gespeichert: `models/lightgbm_egemaps/model.json` (Pickle)

---

## Vergleich der Trainingsprozesse

| Aspekt | Transformer | XGBoost-DDK | LightGBM-eGeMAPS |
|--------|-------------|-------------|------------------|
| **Optimizer** | AdamW | Gradient Boosting | Gradient Boosting |
| **Learning Rate** | 0.00005 | 0.1 | 0.05 |
| **Loss** | Focal Loss (γ=2.0) | Cross-Entropy (weighted) | Cross-Entropy (weighted) |
| **Class Weighting** | Balanced (in Focal Loss) | Balanced (sample weights) | Balanced (sample weights) |
| **Early Stopping** | Ja (Val F1 Macro, patience=10) | Nein | Nein |
| **Batch Training** | Ja (batch_size=16) | Nein (alle Daten) | Nein (alle Daten) |
| **Iterative Training** | Epochs (max 100) | 300 Bäume | Bis Konvergenz |
| **Validation während Training** | Ja (jede Epoch) | Nein | Nein |

---

## Training-Details

### Transformer Training-Details

**Forward Pass während Training:**
1. Features werden auf Device geladen
2. Forward Pass durch Model
3. Loss wird berechnet (Focal Loss)
4. Backward Pass berechnet Gradienten
5. Optimizer aktualisiert Gewichte

**Validation während Training:**
- Model wird auf `eval()` gesetzt
- `torch.no_grad()` deaktiviert Gradienten-Berechnung
- F1 Macro wird für Early Stopping berechnet
- Bestes Model-State wird gespeichert

**Early Stopping:**
- Stoppt Training wenn F1 Macro sich 10 Epochs nicht verbessert
- Lädt bestes Model-State nach Training

### XGBoost/LightGBM Training-Details

**Training:**
- Alle Trainings-Daten werden auf einmal verwendet
- Sample weights werden für jeden Teilnehmer zugewiesen
- Bäume werden sequenziell trainiert
- Keine Validierung während Training

**Class Weighting:**
- Balanced weights werden berechnet
- Werden als sample weights verwendet
- Seltene Klassen erhalten höhere Gewichte

