# Trash Detection AI - Documento Architetturale

## 1. Panoramica del Progetto

### Obiettivo
Sviluppare un'applicazione che, data un'immagine di un oggetto, identifichi automaticamente la categoria di rifiuto a cui appartiene, suggerendo il corretto bidone per lo smaltimento.

### Casi d'Uso
- Utente scatta una foto di un oggetto da buttare
- L'AI analizza l'immagine e classifica il rifiuto
- L'applicazione restituisce la categoria (es. plastica, vetro, carta) e il bidone corretto

---

## 2. Analisi dei Modelli Disponibili

### Modelli Valutati su Hugging Face

| Modello | Architettura | Classi | Pro | Contro |
|---------|--------------|--------|-----|--------|
| [yangy50/garbage-classification](https://huggingface.co/yangy50/garbage-classification) | CNN | 6 | Specifico per rifiuti | Dataset piccolo (2467 img) |
| [rootstrap-org/waste-classifier](https://huggingface.co/rootstrap-org/waste-classifier) | ResNet50 | 6 | Fine-tuned, ben documentato | Single object detection |
| [aculotta/Trashnet](https://huggingface.co/aculotta/Trashnet) | CNN | Multi | Funziona su video | Bias verso plastica/vetro |
| [FathomNet/trash-detector](https://huggingface.co/FathomNet/trash-detector) | Object Detection | Multi | Detection avanzato | Ottimizzato per ambiente marino |

### Modello Consigliato: `rootstrap-org/waste-classifier`

**Motivazioni:**
1. **Architettura Solida**: Basato su ResNet50, una rete convoluzionale con 50 layer che ha vinto ILSVRC 2015
2. **Pre-addestrato**: Già fine-tuned specificamente per la classificazione dei rifiuti domestici
3. **Classi Rilevanti**: 6 categorie pratiche per lo smaltimento quotidiano
4. **Integrazione Facile**: Compatibile con Hugging Face Transformers
5. **Licenza Aperta**: Utilizzabile per progetti personali e commerciali

### Classi Supportate
```
1. Cardboard (Cartone)     → Bidone CARTA
2. Glass (Vetro)           → Bidone VETRO
3. Metal (Metallo)         → Bidone METALLO
4. Paper (Carta)           → Bidone CARTA
5. Plastic (Plastica)      → Bidone PLASTICA
6. Trash (Indifferenziato) → Bidone INDIFFERENZIATO
```

---

## 3. Architettura del Sistema

```
┌─────────────────────────────────────────────────────────────────┐
│                        APPLICAZIONE                              │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│   ┌──────────────┐    ┌──────────────┐    ┌──────────────┐     │
│   │   INPUT      │    │  PROCESSING  │    │   OUTPUT     │     │
│   │              │    │              │    │              │     │
│   │  - Immagine  │───▶│  - Resize    │───▶│  - Categoria │     │
│   │  - Camera    │    │  - Normalize │    │  - Confidence│     │
│   │  - File      │    │  - Inference │    │  - Bidone    │     │
│   └──────────────┘    └──────────────┘    └──────────────┘     │
│                              │                                   │
│                              ▼                                   │
│                    ┌──────────────────┐                         │
│                    │   MODELLO AI     │                         │
│                    │                  │                         │
│                    │  ResNet50        │                         │
│                    │  (waste-classifier)                        │
│                    │                  │                         │
│                    │  Hugging Face    │                         │
│                    └──────────────────┘                         │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### Componenti Principali

#### 3.1 Modulo Input
- **ImageLoader**: Carica immagini da file o URL
- **CameraCapture**: (Opzionale) Acquisizione da webcam
- **Validator**: Verifica formato e dimensioni immagine

#### 3.2 Modulo Processing
- **Preprocessor**: Ridimensiona l'immagine a 224x224 pixel
- **Normalizer**: Normalizza i valori RGB (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
- **ModelInference**: Esegue la predizione attraverso il modello

#### 3.3 Modulo Output
- **Classifier**: Interpreta i logits del modello
- **BinMapper**: Mappa categoria → bidone corretto
- **ResultFormatter**: Formatta il risultato per l'utente

---

## 4. Stack Tecnologico

### Linguaggio
- **Python 3.10+**

### Dipendenze Principali
```
transformers>=4.35.0    # Hugging Face Transformers
torch>=2.0.0            # PyTorch backend
Pillow>=10.0.0          # Manipolazione immagini
```

### Dipendenze Opzionali
```
gradio>=4.0.0           # UI Web (opzionale)
fastapi>=0.104.0        # API REST (opzionale)
streamlit>=1.28.0       # Dashboard (opzionale)
```

---

## 5. Flusso di Lavoro (Pipeline)

```
                    PIPELINE DI CLASSIFICAZIONE

    ┌─────────┐     ┌─────────┐     ┌─────────┐     ┌─────────┐
    │  LOAD   │────▶│ PREPROC │────▶│ PREDICT │────▶│  MAP    │
    └─────────┘     └─────────┘     └─────────┘     └─────────┘
         │               │               │               │
         ▼               ▼               ▼               ▼
    Carica img      Resize 224px    Inferenza       Categoria
    da path/URL     Normalizza      ResNet50        + Bidone
```

### Dettaglio Steps

1. **LOAD**: L'utente fornisce un'immagine (path locale, URL, o base64)
2. **PREPROCESS**:
   - Conversione a RGB se necessario
   - Resize a 224x224 pixel
   - Normalizzazione dei canali colore
3. **PREDICT**:
   - Il tensore viene passato al modello
   - Il modello restituisce logits per ogni classe
   - Softmax per ottenere probabilità
4. **MAP**:
   - Selezione della classe con probabilità maggiore
   - Mapping alla categoria del bidone italiano

---

## 6. Struttura del Progetto

```
venerdi9/
├── ARCHITECTURE.md          # Questo documento
├── README.md                # Documentazione utente
├── requirements.txt         # Dipendenze Python
├── setup.py                 # Configurazione pacchetto
│
├── src/
│   ├── __init__.py
│   ├── classifier.py        # Classe principale WasteClassifier
│   ├── preprocessor.py      # Preprocessing immagini
│   ├── bin_mapper.py        # Mapping categoria → bidone
│   └── utils.py             # Utility generiche
│
├── tests/
│   ├── __init__.py
│   ├── test_classifier.py
│   └── test_images/         # Immagini di test
│
└── examples/
    ├── basic_usage.py       # Esempio base
    └── gradio_app.py        # (Opzionale) UI Gradio
```

---

## 7. Interfaccia Pubblica (API)

### Classe Principale: `WasteClassifier`

```python
class WasteClassifier:
    """Classificatore di rifiuti basato su AI."""

    def __init__(self, model_name: str = "rootstrap-org/waste-classifier"):
        """Inizializza il classificatore caricando il modello."""
        pass

    def classify(self, image_path: str) -> ClassificationResult:
        """
        Classifica un'immagine di rifiuto.

        Args:
            image_path: Percorso dell'immagine da classificare

        Returns:
            ClassificationResult con categoria, bidone e confidence
        """
        pass

    def classify_from_url(self, url: str) -> ClassificationResult:
        """Classifica un'immagine da URL."""
        pass
```

### Dataclass: `ClassificationResult`

```python
@dataclass
class ClassificationResult:
    category: str           # Es: "plastic"
    category_it: str        # Es: "Plastica"
    bin_type: str          # Es: "PLASTICA"
    bin_color: str         # Es: "Giallo"
    confidence: float      # Es: 0.95
    all_predictions: dict  # Tutte le probabilità
```

---

## 8. Mapping Bidoni (Italia)

| Categoria EN | Categoria IT | Bidone | Colore Tipico |
|--------------|--------------|--------|---------------|
| cardboard | Cartone | CARTA | Blu |
| glass | Vetro | VETRO | Verde |
| metal | Metallo | METALLO | Grigio/Blu |
| paper | Carta | CARTA | Blu |
| plastic | Plastica | PLASTICA | Giallo |
| trash | Indifferenziato | INDIFFERENZIATO | Grigio |

> **Nota**: I colori dei bidoni possono variare in base al comune. La mappatura sopra è indicativa.

---

## 9. Considerazioni Tecniche

### Performance
- **Tempo inferenza**: ~50-200ms su CPU, ~10-30ms su GPU
- **Memoria**: ~200MB per il modello caricato
- **Dimensione modello**: ~100MB (ResNet50)

### Limitazioni Note
1. **Single Object**: Il modello classifica un oggetto alla volta
2. **Sfondo**: Funziona meglio con sfondo uniforme
3. **Illuminazione**: Prestazioni ridotte con scarsa illuminazione
4. **Oggetti composti**: Non gestisce oggetti multi-materiale

### Best Practices per le Immagini
- Centrare l'oggetto nell'inquadratura
- Utilizzare sfondo neutro (bianco/grigio)
- Buona illuminazione diffusa
- Evitare riflessi su oggetti metallici/vetro

---

## 10. Roadmap Implementazione

### Fase 1: Core (MVP)
- [ ] Setup ambiente e dipendenze
- [ ] Implementazione `WasteClassifier`
- [ ] Implementazione preprocessing
- [ ] Mapping bidoni italiano
- [ ] Test base

### Fase 2: Enhancement
- [ ] Supporto URL immagini
- [ ] CLI per uso da terminale
- [ ] Logging e error handling

### Fase 3: UI (Opzionale)
- [ ] Interfaccia Gradio/Streamlit
- [ ] API REST con FastAPI
- [ ] Documentazione utente

---

## 11. Fonti e Riferimenti

- [Hugging Face - rootstrap-org/waste-classifier](https://huggingface.co/rootstrap-org/waste-classifier)
- [Hugging Face - microsoft/resnet-50](https://huggingface.co/microsoft/resnet-50)
- [Hugging Face Transformers Documentation](https://huggingface.co/docs/transformers/model_doc/resnet)
- [Deep Residual Learning for Image Recognition (Paper)](https://arxiv.org/abs/1512.03385)
- [Dataset: keremberke/garbage-object-detection](https://huggingface.co/datasets/keremberke/garbage-object-detection)

---

*Documento creato il: 2026-01-09*
*Versione: 1.0*
