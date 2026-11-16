"""Language standardisation for scene graph labels.

Uses spaCy for lemmatisation and WordNet for synonym / hypernym resolution
so that labels from different scene-graph generators are mapped to a
consistent canonical vocabulary before fusion.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from uuid import UUID
from sortedcontainers import SortedSet
#! for some reason importing spacy is causing errors in some scripts that dont use it, so we import it lazily in the Standardiser class
# try:
#     import os
#     os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")
import spacy
# except ImportError:
#     spacy = None
    # print("spaCy is not installed. Please install spaCy to use the Standardiser class.")
from EasySceneGraphFusion.fusion.wordnet import wup_confidence
from EasySceneGraphFusion.base.classes import SceneGraph






class Standardiser(ABC):
    """Normalise object labels and relationship predicates across scene graphs.

    Pipeline applied per label:
        1. Lower-case + strip whitespace
        1.5 Check forced synonym map for known mappings that override other steps
        2. spaCy lemmatisation (``dogs`` → ``dog``)
        3. WordNet-based merging: if two labels share a close enough hypernym
           (above ``wup_threshold``), they are mapped to the same canonical form, also standardise to a known vocabulary if possible.
        4. In strict mode, discard labels/predicates outside the known vocabulary.

    The canonical vocabulary is built lazily as graphs are processed.
    """

    def __init__(self,wup_threshold: float = 0.8,spacy_model: str = "en_core_web_sm"):
        try:
            self.nlp = spacy.load(spacy_model)
        except OSError:
            raise RuntimeError(
                f"spaCy model '{spacy_model}' not found. Please install it with 'python -m spacy download {spacy_model}'."
            )
        self.wup_threshold = wup_threshold
        
        self._object_vocabulary: SortedSet[str] = SortedSet()
        self._predicate_vocabulary: SortedSet[str] = SortedSet()
        self.strict = False # Whether to enforce strict vocabulary adherence, if true than only labels/predicates in the vocabulary are kept
        self.forced_obj_syn_map: dict[str,str] = {}
        self.forced_pred_syn_map: dict[str,str] = {}


    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def set_strict(self, strict: bool) -> None:
        """Set whether to enforce strict vocabulary adherence."""
        self.strict = strict
        
    def set_forced_synonym_maps(self, forced_obj_syn_map: dict[str,str]|None=None, forced_pred_syn_map: dict[str,str]|None=None) -> None:
        """Set the forced synonym maps for objects and predicates."""
        self.forced_obj_syn_map = forced_obj_syn_map if forced_obj_syn_map is not None else {}
        self.forced_pred_syn_map = forced_pred_syn_map if forced_pred_syn_map is not None else {}
        
    def set_vocabulary(self, object_vocabulary: set[str]=None, predicate_vocabulary: set[str] = None, strict: bool = False) -> None:
        """Set a known canonical vocabulary for object labels and optionally for predicates."""
        self._object_vocabulary = SortedSet(object_vocabulary) if object_vocabulary is not None else SortedSet()
        self._predicate_vocabulary = SortedSet(predicate_vocabulary) if predicate_vocabulary is not None else SortedSet()
        if strict:
            self.strict = True

    def standardise(self, graph: SceneGraph) -> SceneGraph:
        """Overwrite object labels and relationship predicates in-place."""
        objects_to_remove = []
        for obj in list(graph.objects.values()):
            new_label = self.canonicalise_label(obj.label)
            if new_label is None:
                objects_to_remove.append(obj.uid)
            else:
                obj.label = new_label
        for uid in objects_to_remove:
            graph.remove(uid)
        relationships_to_remove = []
        for key, rel in list(graph.relationships.items()):
            new_predicate = self.canonicalise_predicate(rel.predicate)
            if new_predicate is None:
                relationships_to_remove.append(key)
            else:
                rel.predicate = new_predicate
        for key in relationships_to_remove:
            graph.remove_relationship(key[0], key[1])
                
        return graph
    
    def canonicalise_label(self, label: str) -> str | None:
        """Return the canonical form of an object *label*."""

        
        # Step 1: Lower-case + strip whitespace
        label = label.strip().lower()
        if label in self._object_vocabulary:
            return label
        # Step 1.5: Check forced synonym map if it exists
        if label in self.forced_obj_syn_map:
            return self.forced_obj_syn_map[label]
        
        # Step 2: Lemmatise the label
        lemma = self._lemmatise(label)
        if lemma in self._object_vocabulary:
            return lemma

        # Step 3: check against every known canonical label via WordNet similarity
        canonical = self._find_match(lemma, self._object_vocabulary)
        if canonical is not None:
            return canonical

        # no match — this lemma becomes its own canonical form
        if not self.strict:
            self._object_vocabulary.add(lemma)
            return lemma
        return None

    def canonicalise_predicate(self, predicate: str) -> str | None:
        """Return the canonical form of a relationship *predicate*."""


        # Step 1: Lower-case + strip whitespace
        predicate = predicate.strip().lower()
        if predicate in self._predicate_vocabulary:
            return predicate
        # Step 1.5: Check forced synonym map if it exists
        if predicate in self.forced_pred_syn_map:
            return self.forced_pred_syn_map[predicate]
        
        # Step 2: Lemmatise the predicate
        lemma = self._lemmatise(predicate)
        if lemma in self._predicate_vocabulary:
            return lemma

        # Step 3: No match — this lemma becomes its own canonical form
        if not self.strict:
            self._predicate_vocabulary.add(lemma)
            return lemma
        return None

    @property
    def label_vocabulary(self) -> set[str]:
        """The current set of canonical object labels."""
        return set(self._object_vocabulary)

    @property
    def predicate_vocabulary(self) -> set[str]:
        """The current set of canonical predicates."""
        return set(self._predicate_vocabulary)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _lemmatise(self, text: str) -> str:
        """Lemmatise a (possibly multi-word) string with spaCy."""
        doc = self.nlp(text)
        return " ".join(token.lemma_ for token in doc).strip()


    @abstractmethod
    def _find_match(self, term: str, candidates: set[str]) -> str | None:
        """Abstract method to find the best match for a term among candidates."""



class WuPalmerStandardiser(Standardiser):
    def __init__(self, *args, wup_threshold: float = 0.9, **kwargs):
        super().__init__(*args, **kwargs)
        self.wup_threshold = wup_threshold
    def _find_match(self, term: str, candidates: set[str]) -> str | None:
        """Return the candidate with highest Wu-Palmer confidence above threshold."""
        best_score = 0.0
        best_candidate = None
        for candidate in candidates:
            score = wup_confidence(term, candidate)
            if score > best_score:
                best_score = score
                best_candidate = candidate
        if best_score >= self.wup_threshold:
            return best_candidate
        return None
