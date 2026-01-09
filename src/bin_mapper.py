"""
Mapping delle categorie di rifiuti ai bidoni italiani.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class BinInfo:
    """Informazioni sul bidone per lo smaltimento."""

    bin_type: str  # Tipo di bidone (es: "PLASTICA")
    bin_color: str  # Colore tipico del bidone
    description: str  # Descrizione in italiano
    tips: str  # Consigli per lo smaltimento


# Mapping delle categorie del modello ai bidoni italiani
BIN_MAPPING: dict[str, BinInfo] = {
    "cardboard": BinInfo(
        bin_type="CARTA",
        bin_color="Blu",
        description="Cartone",
        tips="Appiattire le scatole prima di gettarle. Rimuovere nastro adesivo se presente.",
    ),
    "glass": BinInfo(
        bin_type="VETRO",
        bin_color="Verde",
        description="Vetro",
        tips="Svuotare e sciacquare. Rimuovere tappi metallici. Non gettare ceramica o specchi.",
    ),
    "metal": BinInfo(
        bin_type="METALLO",
        bin_color="Blu/Grigio",
        description="Metallo",
        tips="Svuotare e sciacquare lattine. Schiacciare per ridurre il volume.",
    ),
    "paper": BinInfo(
        bin_type="CARTA",
        bin_color="Blu",
        description="Carta",
        tips="Non gettare carta oleata, plastificata o sporca di cibo.",
    ),
    "plastic": BinInfo(
        bin_type="PLASTICA",
        bin_color="Giallo",
        description="Plastica",
        tips="Svuotare e schiacciare. Verificare il simbolo del riciclo sulla confezione.",
    ),
    "trash": BinInfo(
        bin_type="INDIFFERENZIATO",
        bin_color="Grigio",
        description="Rifiuto indifferenziato",
        tips="Usare solo per materiali non riciclabili. Verificare sempre prima le alternative.",
    ),
}

# Traduzioni delle categorie in italiano
CATEGORY_TRANSLATIONS: dict[str, str] = {
    "cardboard": "Cartone",
    "glass": "Vetro",
    "metal": "Metallo",
    "paper": "Carta",
    "plastic": "Plastica",
    "trash": "Indifferenziato",
}


class BinMapper:
    """Classe per mappare le categorie di rifiuti ai bidoni."""

    def __init__(self) -> None:
        self._mapping = BIN_MAPPING
        self._translations = CATEGORY_TRANSLATIONS

    def get_bin_info(self, category: str) -> Optional[BinInfo]:
        """
        Ottiene le informazioni sul bidone per una categoria.

        Args:
            category: Categoria del rifiuto (es: "plastic")

        Returns:
            BinInfo con le informazioni sul bidone, o None se categoria sconosciuta
        """
        return self._mapping.get(category.lower())

    def get_italian_name(self, category: str) -> str:
        """
        Traduce la categoria in italiano.

        Args:
            category: Categoria in inglese

        Returns:
            Nome in italiano o la categoria originale se non trovata
        """
        return self._translations.get(category.lower(), category)

    def get_all_categories(self) -> list[str]:
        """Restituisce tutte le categorie supportate."""
        return list(self._mapping.keys())

    def format_result(self, category: str) -> str:
        """
        Formatta un messaggio leggibile per l'utente.

        Args:
            category: Categoria del rifiuto

        Returns:
            Messaggio formattato con istruzioni
        """
        bin_info = self.get_bin_info(category)
        if not bin_info:
            return f"Categoria '{category}' non riconosciuta."

        italian_name = self.get_italian_name(category)

        return (
            f"Categoria: {italian_name}\n"
            f"Bidone: {bin_info.bin_type} ({bin_info.bin_color})\n"
            f"Consiglio: {bin_info.tips}"
        )
