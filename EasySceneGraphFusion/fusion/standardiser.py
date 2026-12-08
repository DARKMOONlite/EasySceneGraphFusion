"""Language standardisation for scene graph labels.

Uses spaCy for lemmatisation and WordNet for synonym / hypernym resolution
so that labels from different scene-graph generators are mapped to a
consistent canonical vocabulary before fusion.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from collections import Counter
from uuid import UUID
from sortedcontainers import SortedSet
import spacy
from EasySceneGraphFusion.core.classes import SceneGraph

class Standardiser(ABC):
    """Normalise object labels and relationship predicates across scene graphs.

    Pipeline applied per label:
        1. Lower-case + strip whitespace
        1.5 Check forced synonym map for known mappings that override other steps
        2. spaCy lemmatisation (``dogs`` → ``dog``), can be disabled with ``disable_lemma=True``
        3. WordNet-based merging: if two labels share a close enough hypernym
           (above ``wup_threshold``), they are mapped to the same canonical form, also standardise to a known vocabulary if possible.
        4. In strict mode, discard labels/predicates outside the known vocabulary.

    The canonical vocabulary is built lazily as graphs are processed.
    """

    def __init__(self,wup_threshold: float = 0.8,disable_lemma: bool = False,spacy_model: str = "en_core_web_sm"):
        if not disable_lemma:
            try:
                self.nlp = spacy.load(spacy_model)
            except OSError:
                raise RuntimeError(
                    f"spaCy model '{spacy_model}' not found. Please install it with 'python -m spacy download {spacy_model}'."
                )
        self.wup_threshold = wup_threshold
        self.disable_lemma = disable_lemma
        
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
            new_labels = Counter()
            for label, score in obj.labels.items():
                canonical = self.canonicalise_label(label)
                if canonical is not None:
                    new_labels[canonical] += score
            if not new_labels:
                objects_to_remove.append(obj.uid)
            else:
                obj.labels = dict(new_labels)
        for uid in objects_to_remove:
            graph.remove(uid)
        relationships_to_remove = []
        for uid, rel in list(graph.relationships.items()):
            new_predicates = Counter()
            for predicate, score in rel.predicates.items():
                canonical = self.canonicalise_predicate(predicate)
                if canonical is not None:
                    new_predicates[canonical] += score
            if not new_predicates:
                relationships_to_remove.append(uid)
            else:
                rel.predicates = dict(new_predicates)
        for uid in relationships_to_remove:
            graph.remove_relationship(uid)
                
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
        if self.disable_lemma: # If lemmatization is disabled, return the text as-is
            return text
        doc = self.nlp(text)
        return " ".join(token.lemma_ for token in doc).strip()


    @abstractmethod
    def _find_match(self, term: str, candidates: set[str]) -> str | None:
        """Abstract method to find the best match for a term among candidates."""







