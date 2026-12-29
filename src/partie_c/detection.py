"""Adaptateur LettuceDetect partagé par le notebook et le calcul des scores."""
import ast
import json
import math
import os
import re
from collections.abc import Mapping

from src.evaluation import SEUIL_FIXE

MODELE_PAR_DEFAUT = "KRLabsOrg/lettucedect-base-modernbert-en-v1"
REVISION_MODELE = "bbd77832f52f9bd87546a3924c032467921f5c34"
SEUIL_ALERTE = SEUIL_FIXE["lettuce"]


def _contextes(sources):
    """Convertit les passages RAGTruth (ou une saisie utilisateur) en textes."""
    if sources is None:
        return []
    if isinstance(sources, str):
        texte = sources.strip()
        if not texte:
            return []
        # RAGTruth stocke les trois passages dans une chaîne. LettuceDetect
        # les numérote lui-même et inscrit leur nombre dans la consigne.
        if re.match(r"(?i)^passage 1:", texte):
            morceaux = re.split(r"(?im)^passage (\d+):[ \t]*", texte)
            if morceaux[1::2] == ["1", "2", "3"]:
                return [p.strip() for p in morceaux[2::2]]
        try:
            sources = json.loads(texte)
        except json.JSONDecodeError:
            try:
                sources = ast.literal_eval(texte)
            except (ValueError, SyntaxError):
                return [texte]
    if isinstance(sources, Mapping):
        sources = [sources]
    elif not isinstance(sources, (list, tuple)):
        sources = [sources]

    contextes = []
    for source in sources:
        if isinstance(source, Mapping):
            texte = source.get("text", source.get("passage", ""))
        else:
            texte = source
        if texte is not None and str(texte).strip():
            contextes.append(str(texte).strip())
    return contextes


def charger_detecteur(model_path=None, device=None):
    """Charge le modèle anglais LettuceDetect, téléchargé par Hugging Face au besoin."""
    try:
        from lettucedetect.models.inference import HallucinationDetector
    except ImportError as exc:
        raise RuntimeError(
            "LettuceDetect n'est pas installé. Installez les dépendances avec "
            "`pip install -r requirements.txt`."
        ) from exc

    modele = model_path or os.environ.get("LETTUCE_MODEL", MODELE_PAR_DEFAUT)
    options = {"revision": REVISION_MODELE} if modele == MODELE_PAR_DEFAUT else {}
    return HallucinationDetector(
        method="transformer",
        model_path=modele,
        device=device,
        **options,
    )


def analyser(detecteur, question, sources, reponse, seuil=SEUIL_ALERTE):
    """Retourne les segments signalés et le score maximal de la réponse."""
    contextes = _contextes(sources)
    if not contextes or not str(reponse).strip():
        raise ValueError("Fournir au moins un passage et une réponse.")
    predictions = detecteur.predict(
        context=contextes,
        question=str(question),
        answer=str(reponse),
        output_format="spans",
    )
    if isinstance(predictions, Mapping):
        predictions = predictions.get("predictions", predictions.get("spans"))
    if predictions is None:
        raise ValueError("Sortie LettuceDetect sans liste de segments.")

    segments = []
    for prediction in predictions:
        if not isinstance(prediction, Mapping):
            prediction = vars(prediction)
        valeur = prediction.get("confidence", prediction.get("hallucination_score"))
        if valeur is None or "text" not in prediction:
            raise ValueError("Segment LettuceDetect sans texte ou sans confiance.")
        confiance = float(valeur)
        if not math.isfinite(confiance) or not 0 <= confiance <= 1:
            raise ValueError("Confiance LettuceDetect hors de [0, 1].")
        segments.append({
            "start": prediction.get("start"),
            "end": prediction.get("end"),
            "text": str(prediction["text"]),
            "confidence": confiance,
        })

    score = max((segment["confidence"] for segment in segments), default=0.0)
    return {"score": score, "alerte": score >= seuil, "segments": segments}
