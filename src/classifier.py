"""
Classificatore principale per il riconoscimento dei rifiuti.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

from .bin_mapper import BinMapper, BinInfo
from .preprocessor import ImagePreprocessor


@dataclass
class ClassificationResult:
    """Risultato della classificazione di un rifiuto."""

    category: str  # Categoria in inglese (es: "plastic")
    category_it: str  # Categoria in italiano (es: "Plastica")
    bin_type: str  # Tipo di bidone (es: "PLASTICA")
    bin_color: str  # Colore del bidone (es: "Giallo")
    confidence: float  # Confidenza della predizione (0-1)
    tips: str  # Consigli per lo smaltimento
    all_predictions: dict[str, float] = field(default_factory=dict)

    def __str__(self) -> str:
        """Rappresentazione leggibile del risultato."""
        confidence_pct = self.confidence * 100
        return (
            f"Oggetto identificato: {self.category_it}\n"
            f"Bidone: {self.bin_type} ({self.bin_color})\n"
            f"Confidenza: {confidence_pct:.1f}%\n"
            f"Consiglio: {self.tips}"
        )

    def to_dict(self) -> dict:
        """Converte il risultato in dizionario."""
        return {
            "category": self.category,
            "category_it": self.category_it,
            "bin_type": self.bin_type,
            "bin_color": self.bin_color,
            "confidence": self.confidence,
            "tips": self.tips,
            "all_predictions": self.all_predictions,
        }


class WasteClassifier:
    """
    Classificatore di rifiuti basato su AI.

    Utilizza un modello pre-addestrato da Hugging Face per classificare
    immagini di rifiuti e determinare il corretto bidone per lo smaltimento.
    """

    DEFAULT_MODEL = "rootstrap-org/waste-classifier"

    # Mapping delle label del modello alle nostre categorie
    LABEL_MAPPING = {
        "cardboard": "cardboard",
        "glass": "glass",
        "metal": "metal",
        "paper": "paper",
        "plastic": "plastic",
        "trash": "trash",
    }

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:
        """
        Inizializza il classificatore.

        Args:
            model_name: Nome del modello Hugging Face (default: rootstrap-org/waste-classifier)
            device: Device per l'inferenza ("cpu", "cuda", "mps"). Se None, auto-detect.
        """
        self.model_name = model_name or self.DEFAULT_MODEL
        self.device = self._detect_device(device)

        # Carica i componenti
        self._preprocessor = ImagePreprocessor()
        self._bin_mapper = BinMapper()

        # Carica modello e processor
        self._image_processor = AutoImageProcessor.from_pretrained(self.model_name)
        self._model = AutoModelForImageClassification.from_pretrained(self.model_name)
        self._model.to(self.device)
        self._model.eval()

    def _detect_device(self, device: Optional[str]) -> str:
        """Rileva automaticamente il device migliore disponibile."""
        if device:
            return device

        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def classify(
        self,
        image_source: Union[str, Path, Image.Image],
    ) -> ClassificationResult:
        """
        Classifica un'immagine di rifiuto.

        Args:
            image_source: Sorgente dell'immagine (path, URL, o PIL.Image)

        Returns:
            ClassificationResult con categoria, bidone e confidenza
        """
        # Carica e prepara l'immagine
        image = self._preprocessor.load_image(image_source)

        # Preprocessing per il modello
        inputs = self._image_processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Inferenza
        with torch.no_grad():
            outputs = self._model(**inputs)
            logits = outputs.logits

        # Calcola probabilità
        probabilities = torch.nn.functional.softmax(logits, dim=-1)
        probs = probabilities[0].cpu().numpy()

        # Ottieni predizione principale
        predicted_idx = probs.argmax()
        predicted_label = self._model.config.id2label[predicted_idx]
        confidence = float(probs[predicted_idx])

        # Normalizza la label
        category = self._normalize_label(predicted_label)

        # Ottieni informazioni sul bidone
        bin_info = self._bin_mapper.get_bin_info(category)
        category_it = self._bin_mapper.get_italian_name(category)

        # Costruisci dizionario con tutte le predizioni
        all_predictions = {}
        for idx, prob in enumerate(probs):
            label = self._model.config.id2label[idx]
            normalized = self._normalize_label(label)
            all_predictions[normalized] = float(prob)

        return ClassificationResult(
            category=category,
            category_it=category_it,
            bin_type=bin_info.bin_type if bin_info else "SCONOSCIUTO",
            bin_color=bin_info.bin_color if bin_info else "N/A",
            confidence=confidence,
            tips=bin_info.tips if bin_info else "",
            all_predictions=all_predictions,
        )

    def _normalize_label(self, label: str) -> str:
        """Normalizza la label del modello alla nostra convenzione."""
        label_lower = label.lower()

        # Cerca nel mapping
        for key in self.LABEL_MAPPING:
            if key in label_lower:
                return self.LABEL_MAPPING[key]

        return label_lower

    def classify_batch(
        self,
        image_sources: list[Union[str, Path, Image.Image]],
    ) -> list[ClassificationResult]:
        """
        Classifica un batch di immagini.

        Args:
            image_sources: Lista di sorgenti immagine

        Returns:
            Lista di ClassificationResult
        """
        return [self.classify(source) for source in image_sources]

    @property
    def supported_categories(self) -> list[str]:
        """Restituisce le categorie supportate."""
        return self._bin_mapper.get_all_categories()

    def get_model_info(self) -> dict:
        """Restituisce informazioni sul modello caricato."""
        return {
            "model_name": self.model_name,
            "device": self.device,
            "num_labels": self._model.config.num_labels,
            "labels": list(self._model.config.id2label.values()),
        }
