#!/usr/bin/env python3
"""
Esempio base di utilizzo del classificatore di rifiuti.

Questo script mostra come utilizzare WasteClassifier per identificare
il tipo di rifiuto in un'immagine e determinare il bidone corretto.
"""

import sys
from pathlib import Path

# Aggiungi la directory src al path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src import WasteClassifier


def main():
    """Esempio di utilizzo del classificatore."""

    print("=" * 60)
    print("  TRASH DETECTION AI - Classificatore di Rifiuti")
    print("=" * 60)
    print()

    # Inizializza il classificatore
    print("Caricamento del modello...")
    classifier = WasteClassifier()

    # Mostra info sul modello
    info = classifier.get_model_info()
    print(f"Modello: {info['model_name']}")
    print(f"Device: {info['device']}")
    print(f"Categorie supportate: {', '.join(classifier.supported_categories)}")
    print()

    # Esempio con URL (immagine di una bottiglia di plastica)
    # Puoi sostituire con un path locale o altro URL
    test_url = "https://upload.wikimedia.org/wikipedia/commons/thumb/3/36/Plastic_bottle_caps.jpg/640px-Plastic_bottle_caps.jpg"

    print(f"Classificazione immagine da URL...")
    print(f"URL: {test_url}")
    print()

    try:
        result = classifier.classify(test_url)

        print("-" * 40)
        print("RISULTATO:")
        print("-" * 40)
        print(result)
        print()

        # Mostra tutte le predizioni
        print("Tutte le probabilità:")
        for category, prob in sorted(
            result.all_predictions.items(), key=lambda x: x[1], reverse=True
        ):
            bar = "█" * int(prob * 20)
            print(f"  {category:12} {prob*100:5.1f}% {bar}")

    except Exception as e:
        print(f"Errore durante la classificazione: {e}")
        print()
        print("Prova con un'immagine locale:")
        print("  result = classifier.classify('/path/to/image.jpg')")


def example_local_file():
    """Esempio con file locale."""
    classifier = WasteClassifier()

    # Sostituisci con il path della tua immagine
    image_path = "/path/to/your/image.jpg"

    result = classifier.classify(image_path)
    print(result)


def example_batch():
    """Esempio con batch di immagini."""
    classifier = WasteClassifier()

    images = [
        "/path/to/bottle.jpg",
        "/path/to/newspaper.jpg",
        "/path/to/can.jpg",
    ]

    results = classifier.classify_batch(images)

    for img, result in zip(images, results):
        print(f"{img}: {result.category_it} -> {result.bin_type}")


if __name__ == "__main__":
    main()
