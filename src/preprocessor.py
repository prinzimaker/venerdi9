"""
Preprocessing delle immagini per il classificatore.
"""

import io
from pathlib import Path
from typing import Union
from urllib.request import urlopen
from urllib.error import URLError

from PIL import Image


class ImagePreprocessor:
    """Classe per il preprocessing delle immagini."""

    SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}

    def __init__(self) -> None:
        pass

    def load_image(self, source: Union[str, Path, Image.Image]) -> Image.Image:
        """
        Carica un'immagine da varie sorgenti.

        Args:
            source: Può essere:
                - Path locale (str o Path)
                - URL (str che inizia con http/https)
                - Oggetto PIL.Image già caricato

        Returns:
            Immagine PIL in formato RGB

        Raises:
            ValueError: Se il formato non è supportato
            FileNotFoundError: Se il file non esiste
            URLError: Se l'URL non è raggiungibile
        """
        if isinstance(source, Image.Image):
            return self._ensure_rgb(source)

        source_str = str(source)

        # URL
        if source_str.startswith(("http://", "https://")):
            return self._load_from_url(source_str)

        # File locale
        return self._load_from_file(Path(source_str))

    def _load_from_file(self, path: Path) -> Image.Image:
        """Carica un'immagine da file locale."""
        if not path.exists():
            raise FileNotFoundError(f"File non trovato: {path}")

        if path.suffix.lower() not in self.SUPPORTED_FORMATS:
            raise ValueError(
                f"Formato non supportato: {path.suffix}. "
                f"Formati supportati: {self.SUPPORTED_FORMATS}"
            )

        image = Image.open(path)
        return self._ensure_rgb(image)

    def _load_from_url(self, url: str) -> Image.Image:
        """Carica un'immagine da URL."""
        try:
            with urlopen(url, timeout=30) as response:
                image_data = response.read()
            image = Image.open(io.BytesIO(image_data))
            return self._ensure_rgb(image)
        except URLError as e:
            raise URLError(f"Impossibile scaricare l'immagine da {url}: {e}")

    def _ensure_rgb(self, image: Image.Image) -> Image.Image:
        """
        Converte l'immagine in RGB se necessario.

        Gestisce immagini RGBA, L (grayscale), P (palette), ecc.
        """
        if image.mode == "RGB":
            return image

        if image.mode == "RGBA":
            # Crea sfondo bianco per trasparenza
            background = Image.new("RGB", image.size, (255, 255, 255))
            background.paste(image, mask=image.split()[3])
            return background

        return image.convert("RGB")

    def validate_image(self, image: Image.Image) -> dict:
        """
        Valida un'immagine e restituisce informazioni utili.

        Args:
            image: Immagine PIL

        Returns:
            Dizionario con informazioni sull'immagine
        """
        width, height = image.size
        min_dimension = min(width, height)

        return {
            "width": width,
            "height": height,
            "mode": image.mode,
            "format": image.format,
            "is_valid_size": min_dimension >= 32,
            "recommended_resize": min_dimension < 224,
        }
