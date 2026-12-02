from EasySceneGraphFusion.fusion.standardiser import Standardiser
import fasttext




def fasttext_confidence(model,term: str, candidate: str) -> float:
    """Compute the FastText confidence score between two terms."""
    # Load a pre-trained FastText model (replace with actual model path)
    
    return float(model.get_word_vector(term).dot(model.get_word_vector(candidate)))


class FastTextStandardiser(Standardiser):
    def __init__(self, *args, ft_threshold: float = 0.7, **kwargs):
        super().__init__(*args, **kwargs)
        fasttext.util.download_model("en", if_exists="ignore")
        self.model = fasttext.load_model("cc.en.300.bin")
        self.ft_threshold = ft_threshold

    def _find_match(self, term: str, candidates: set[str]) -> str | None:
        """Return the candidate with highest FastText confidence above threshold."""
        best_score = 0.0
        best_candidate = None
        for candidate in candidates:
            score = fasttext_confidence(self.model, term, candidate)
            if score > best_score:
                best_score = score
                best_candidate = candidate
        if best_score >= self.ft_threshold:
            return best_candidate
        return None