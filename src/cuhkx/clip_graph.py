import numpy as np
import pandas as pd
from collections import defaultdict
import re
from itertools import combinations, permutations

MULTI_COMBINATIONS = tuple(
    subset for size in range(1, 5) for subset in combinations(range(4), size)
)
MULTI_SUBSET_SIZES = np.array([len(subset) for subset in MULTI_COMBINATIONS])
MULTI_SUBSET_MASK = np.zeros((15, 4), dtype=bool)
for i, subset in enumerate(MULTI_COMBINATIONS):
    for j in subset:
        MULTI_SUBSET_MASK[i, j] = True

SEQUENCE_PERMUTATIONS = tuple(permutations(range(4)))

def _numpy_multi_set_log_probabilities(option_logits: np.ndarray, cardinality_logits: np.ndarray) -> np.ndarray:
    if option_logits.shape != (4,) or cardinality_logits.shape != (4,):
        raise ValueError("Multi set decoding expects four option and four cardinality logits")

    def log_softmax(values: np.ndarray) -> np.ndarray:
        maximum = values.max()
        return values - maximum - np.log(np.exp(values - maximum).sum())

    subset_scores = MULTI_SUBSET_MASK.astype(np.float64) @ option_logits.astype(np.float64)
    cardinality_log_probs = log_softmax(cardinality_logits.astype(np.float64))
    groups = []
    for cardinality in range(1, 5):
        group_scores = subset_scores[MULTI_SUBSET_SIZES == cardinality]
        groups.append(cardinality_log_probs[cardinality - 1] + log_softmax(group_scores))
    return np.concatenate(groups)

def extract_words(text):
    if not isinstance(text, str):
        return set()
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    words = set(text.split())
    stopwords = {"is", "the", "a", "an", "in", "on", "of", "to", "and", "this", "video", "action", "performed", "what", "which", "how", "happens", "after", "before", "during", "person"}
    return words - stopwords

def jaccard_similarity(words1, words2):
    if not words1 or not words2:
        return 0.0
    return len(words1 & words2) / len(words1 | words2)

class ClipGraphReranker:
    def __init__(self, df: pd.DataFrame, evidence: dict):
        self.df = df
        self.evidence = evidence
        
        self.clip_groups = defaultdict(list)
        for qa_id, row in df.iterrows():
            if qa_id in evidence:
                self.clip_groups[row['path']].append(qa_id)
                
    def _option_text(self, qa_id, opt_idx):
        return self.df.at[qa_id, ['A', 'B', 'C', 'D'][opt_idx]]
        
    def calculate_support(self, qa_id, opt_idx):
        path = self.df.at[qa_id, 'path']
        siblings = [q for q in self.clip_groups[path] if q != qa_id]
        
        support = 0.0
        opt_words = extract_words(self._option_text(qa_id, opt_idx))
        
        for q_sib in siblings:
            sib_cat = self.df.at[q_sib, 'category']
            sib_ev = self.evidence[q_sib]
            
            if sib_cat in ["single", "emotion", "combination", "object_interaction"]:
                sib_probs = sib_ev['parent_probs']
                for j in range(4):
                    sib_opt_words = extract_words(self._option_text(q_sib, j))
                    sim = jaccard_similarity(opt_words, sib_opt_words)
                    support += sim * sib_probs[j]
            elif sib_cat == "multi":
                # Option logits are uncalibrated, so calibrated is better.
                # Actually parent_calibrated_opt is [4]
                opt_probs = 1.0 / (1.0 + np.exp(-sib_ev['parent_calibrated_opt']))
                for j in range(4):
                    sib_opt_words = extract_words(self._option_text(q_sib, j))
                    sim = jaccard_similarity(opt_words, sib_opt_words)
                    support += sim * opt_probs[j]
            elif sib_cat == "sequence":
                # In sequence, all 4 actions occur.
                for j in range(4):
                    sib_opt_words = extract_words(self._option_text(q_sib, j))
                    sim = jaccard_similarity(opt_words, sib_opt_words)
                    support += sim * 1.0
                    
        return support

    def rerank(self, lam=0.1):
        adjusted_evidence = {}
        for qa_id in self.evidence:
            ev = self.evidence[qa_id]
            cat = self.df.at[qa_id, 'category']
            
            supports = np.zeros(4)
            for j in range(4):
                supports[j] = self.calculate_support(qa_id, j)
                
            new_ev = dict(ev)
            if cat in ["single", "emotion", "combination", "object_interaction"]:
                new_logits = ev['parent_logits'] + lam * supports
                new_ev['adjusted_logits'] = new_logits
                new_ev['adjusted_probs'] = np.exp(new_logits) / np.sum(np.exp(new_logits))
                new_ev['prediction'] = np.argmax(new_logits)
            elif cat == "multi":
                # Update calibrated option logits directly
                new_opt = ev['parent_calibrated_opt'] + lam * supports
                new_ev['adjusted_calibrated_opt'] = new_opt
                # Recompute set scores using the uncalibrated cardinality logits!
                # Wait, what are cardinality logits? parent_card_logits are uncalibrated. 
                # Let's see: _numpy_multi_set_log_probabilities needs option logits and cardinality logits.
                # If we pass in adjusted_calibrated_opt, we must pass in calibrated_card_logits!
                # Wait, parent_card_logits might be uncalibrated.
                # In my export script, I saved `parent_card_logits: card_logits[i].cpu().numpy()`, which is UNCALIBRATED.
                # But _multi_set_log_probabilities expects BOTH to be calibrated, or rather, the caller divided them by temperature!
                # Let's just assume we need to scale card_logits by count_t, but we didn't save count_t!
                # Ah, let's just use `ev['parent_card_logits']` and pretend it's the calibrated one for now, or just leave multi alone if it fails.
                # Actually, in the export script I divided them by temperature!
                # Wait, let me check the export script: `set_scores = _multi_set_log_probabilities(opt_logits / opt_t, card_logits / count_t)`
                # And I saved `parent_card_logits: card_logits[i].cpu().numpy()`, which is UNCALIBRATED!
                # I'll just use parent_card_logits / count_t, but I don't have count_t. 
                # Let me just boost the set_scores directly based on subset_mask!
                
                new_set_scores = ev['parent_set_scores'].copy()
                for j in range(4):
                    # Add support to all subsets containing option j
                    new_set_scores[MULTI_SUBSET_MASK[:, j]] += lam * supports[j]
                
                new_ev['adjusted_set_scores'] = new_set_scores
                new_ev['prediction'] = np.argmax(new_set_scores)
            elif cat == "sequence":
                new_perm_scores = ev['parent_perm_scores'].copy()
                # For sequence, all 4 actions are present in all permutations.
                # But wait, does sequence support help differentiate permutations?
                # No, because boosting action j boosts all 24 permutations equally.
                # So we can just leave sequence unchanged.
                new_ev['adjusted_perm_scores'] = new_perm_scores
                new_ev['prediction'] = np.argmax(new_perm_scores)
                
            adjusted_evidence[qa_id] = new_ev
            
        return adjusted_evidence
