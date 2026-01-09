#!/usr/bin/env python3
"""
CLI per il classificatore di rifiuti.

Uso:
    python classify.py <immagine>
    python classify.py --url <url_immagine>

Esempi:
    python classify.py foto_bottiglia.jpg
    python classify.py --url https://example.com/bottle.jpg
"""

import argparse
import sys
from pathlib import Path

from src import WasteClassifier


def main():
    parser = argparse.ArgumentParser(
        description="Classifica un'immagine di rifiuto e indica il bidone corretto.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Esempi:
  python classify.py bottiglia.jpg
  python classify.py --url https://example.com/image.jpg
  python classify.py --verbose lattina.png
        """,
    )

    parser.add_argument(
        "image",
        nargs="?",
        help="Path dell'immagine da classificare",
    )

    parser.add_argument(
        "--url",
        "-u",
        help="URL dell'immagine da classificare",
    )

    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Mostra tutte le probabilità",
    )

    parser.add_argument(
        "--json",
        "-j",
        action="store_true",
        help="Output in formato JSON",
    )

    args = parser.parse_args()

    # Verifica input
    if not args.image and not args.url:
        parser.print_help()
        print("\nErrore: Specificare un'immagine o un URL.")
        sys.exit(1)

    image_source = args.url if args.url else args.image

    # Verifica che il file esista (se locale)
    if not args.url:
        if not Path(image_source).exists():
            print(f"Errore: File non trovato: {image_source}")
            sys.exit(1)

    try:
        # Carica il classificatore
        print("Caricamento modello...", file=sys.stderr)
        classifier = WasteClassifier()

        # Classifica
        print("Classificazione in corso...", file=sys.stderr)
        result = classifier.classify(image_source)

        # Output
        if args.json:
            import json

            print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
        else:
            print()
            print("=" * 50)
            print(result)
            print("=" * 50)

            if args.verbose:
                print("\nTutte le probabilità:")
                for category, prob in sorted(
                    result.all_predictions.items(),
                    key=lambda x: x[1],
                    reverse=True,
                ):
                    bar = "█" * int(prob * 30)
                    print(f"  {category:12} {prob*100:5.1f}% {bar}")

    except Exception as e:
        print(f"Errore: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
