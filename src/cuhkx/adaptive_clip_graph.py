import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Tuple
from collections import defaultdict
import warnings

@dataclass
class QuestionPredictionState:
    qa_id: str
    clip_key: str
    category: str
    candidate_labels: tuple
    probabilities: np.ndarray
    candidate_embeddings: np.ndarray

class AdaptiveClipGraph:
    def __init__(self, config: dict):
        self.config = config
        self.lambda_max = config.get("lambda_max", 1.0)
        self.graph_reliability_min = config.get("graph_reliability_min", 0.5)
        self.null_thresholds = config.get("null_thresholds", {})
        self.null_quantile = config.get("null_quantile", 0.95)
        self.global_null_fallback = config.get("global_null_fallback", 0.0)
        self.graph_z_clip = config.get("graph_z_clip", 2.0)
        
    def _normalize(self, x, eps=1e-12):
        norm = np.linalg.norm(x, axis=-1, keepdims=True)
        return x / np.maximum(norm, eps)
        
    def _entropy(self, p, eps=1e-8):
        K = len(p)
        if K <= 1: return 0.0
        return -np.sum(p * np.log(p + eps)) / np.log(K)
        
    def _reliability(self, p, eps=1e-8):
        H = self._entropy(p, eps)
        sorted_p = np.sort(p)[::-1]
        m = sorted_p[0] - sorted_p[1] if len(sorted_p) > 1 else 1.0
        return np.clip(((1.0 - H) + m) / 2.0, 0.0, 1.0)
        
    def _target_uncertainty(self, p):
        sorted_p = np.sort(p)[::-1]
        m = sorted_p[0] - sorted_p[1] if len(sorted_p) > 1 else 1.0
        return 1.0 - m
        
    def _null_threshold(self, cat_target, cat_source):
        return self.null_thresholds.get(f"{cat_target}_{cat_source}", self.global_null_fallback)
        
    def _get_compatibility(self, E_i, E_j):
        E_i = self._normalize(E_i)
        E_j = self._normalize(E_j)
        C_ij = E_i @ E_j.T
        D_ij = C_ij - C_ij.mean(axis=0, keepdims=True)
        return D_ij

    def get_raw_messages(self, states: List[QuestionPredictionState]) -> dict:
        """Calculate pairwise unweighted messages and relevances, useful for null fitting."""
        results = {}
        for i, target in enumerate(states):
            for j, source in enumerate(states):
                if i == j: continue
                D_ij = self._get_compatibility(target.candidate_embeddings, source.candidate_embeddings)
                v_l = np.mean(D_ij**2, axis=0)
                r_ji = np.sqrt(np.sum(source.probabilities * v_l))
                M_ji = D_ij @ source.probabilities
                results[(target.qa_id, source.qa_id)] = {
                    'r_ji': r_ji,
                    'M_ji': M_ji
                }
        return results

    def fit_null_thresholds(self, states: List[QuestionPredictionState], seed=42, max_samples=5000):
        """Fit null relevance thresholds using questions from DIFFERENT clips."""
        rng = np.random.RandomState(seed)
        
        # Group by category
        cat_to_nodes = defaultdict(list)
        for s in states:
            cat_to_nodes[s.category].append(s)
            
        cats = list(cat_to_nodes.keys())
        null_samples = defaultdict(list)
        
        for c_tgt in cats:
            for c_src in cats:
                tgt_nodes = cat_to_nodes[c_tgt]
                src_nodes = cat_to_nodes[c_src]
                
                # Sample random pairs
                pairs_tried = 0
                while len(null_samples[f"{c_tgt}_{c_src}"]) < max_samples and pairs_tried < max_samples * 10:
                    pairs_tried += 1
                    t = tgt_nodes[rng.randint(len(tgt_nodes))]
                    s = src_nodes[rng.randint(len(src_nodes))]
                    if t.clip_key == s.clip_key: continue
                    
                    D_ij = self._get_compatibility(t.candidate_embeddings, s.candidate_embeddings)
                    v_l = np.mean(D_ij**2, axis=0)
                    r_ji = np.sqrt(np.sum(s.probabilities * v_l))
                    null_samples[f"{c_tgt}_{c_src}"].append(r_ji)
                    
        thresholds = {}
        all_samples = []
        for pair, samples in null_samples.items():
            if len(samples) > 100:
                thresholds[pair] = float(np.quantile(samples, self.null_quantile))
            all_samples.extend(samples)
            
        self.global_null_fallback = float(np.quantile(all_samples, self.null_quantile)) if all_samples else 0.0
        self.null_thresholds = thresholds
        
        return thresholds

    def rerank(self, states: List[QuestionPredictionState], return_diagnostics=False) -> dict:
        """One-pass propagation on questions grouped by clip."""
        # Group by clip
        clip_groups = defaultdict(list)
        for s in states:
            clip_groups[s.clip_key].append(s)
            
        results = {}
        diagnostics = {}
        edge_diagnostics = []
        
        for clip_key, group in clip_groups.items():
            # Calculate all reliable source stats
            source_stats = {}
            for s in group:
                a_j = self._reliability(s.probabilities)
                source_stats[s.qa_id] = {'a_j': a_j, 'p_j': s.probabilities, 'E_j': s.candidate_embeddings, 'state': s}
                
            for t in group:
                target_qa = t.qa_id
                u_i = self._target_uncertainty(t.probabilities)
                
                k_N = np.argmax(t.probabilities)
                
                if len(group) == 1:
                    results[target_qa] = k_N
                    if return_diagnostics:
                        diagnostics[target_qa] = self._make_diag(t, 0, k_N, k_N, u_i, 0, 0, 0, 0, 0, 0.0, k_N)
                    continue
                    
                b_ji_list = []
                M_ji_list = []
                a_j_list = []
                r_ji_list = []
                rmin_list = []
                e_ji_list = []
                sources_used = []
                
                for s in group:
                    if s.qa_id == target_qa: continue
                    D_ij = self._get_compatibility(t.candidate_embeddings, s.candidate_embeddings)
                    v_l = np.mean(D_ij**2, axis=0)
                    r_ji = np.sqrt(np.sum(s.probabilities * v_l))
                    r_min = self._null_threshold(t.category, s.category)
                    
                    b_ji = max(r_ji - r_min, 0)
                    if b_ji > 0:
                        M_ji = D_ij @ s.probabilities
                        e_ji = np.clip((r_ji - r_min) / max(r_min, 1e-6), 0.0, 1.0)
                        
                        b_ji_list.append(b_ji)
                        M_ji_list.append(M_ji)
                        a_j_list.append(source_stats[s.qa_id]['a_j'])
                        r_ji_list.append(r_ji)
                        rmin_list.append(r_min)
                        e_ji_list.append(e_ji)
                        sources_used.append(s.qa_id)
                        
                        if return_diagnostics:
                            edge_diagnostics.append({
                                'target_qa_id': target_qa,
                                'source_qa_id': s.qa_id,
                                'source_category': s.category,
                                'source_reliability': source_stats[s.qa_id]['a_j'],
                                'edge_relevance': r_ji,
                                'edge_threshold': r_min,
                                'edge_excess': b_ji,
                                'source_message_top_candidate': np.argmax(M_ji)
                            })
                            
                if sum(b_ji_list) == 0:
                    results[target_qa] = k_N
                    if return_diagnostics:
                        diagnostics[target_qa] = self._make_diag(t, len(group)-1, k_N, k_N, u_i, 0, 0, 0, 0, 0, 0.0, k_N)
                    continue
                    
                # Weights
                b_ji_arr = np.array(b_ji_list)
                w_ji = b_ji_arr / (np.sum(b_ji_arr) + 1e-12)
                
                # Graph support
                g_i = np.zeros(len(t.probabilities))
                for idx in range(len(b_ji_list)):
                    g_i += w_ji[idx] * a_j_list[idx] * M_ji_list[idx]
                    
                k_G = np.argmax(g_i)
                
                # Consensus
                c_i_num = 0.0
                c_i_den = 0.0
                for idx in range(len(b_ji_list)):
                    k_j_star = np.argmax(M_ji_list[idx])
                    val = w_ji[idx] * a_j_list[idx]
                    if k_j_star == k_G:
                        c_i_num += val
                    c_i_den += val
                c_i = c_i_num / (c_i_den + 1e-12)
                
                # Average source reliability & edge quality
                a_bar_i = np.sum(w_ji * np.array(a_j_list))
                e_i = np.sum(w_ji * np.array(e_ji_list))
                
                A_i = np.clip(a_bar_i * c_i * e_i, 0.0, 1.0)
                
                # Normalize graph support
                mu_i = np.mean(g_i)
                sigma_i = np.std(g_i)
                
                if sigma_i < 1e-6 or k_G == k_N:
                    results[target_qa] = k_N
                    if return_diagnostics:
                        diagnostics[target_qa] = self._make_diag(t, len(group)-1, k_N, k_G, u_i, A_i, c_i, a_bar_i, e_i, len(b_ji_list), 0.0, k_N)
                    continue
                    
                g_tilde_i = np.clip((g_i - mu_i) / (sigma_i + 1e-12), -self.graph_z_clip, self.graph_z_clip)
                
                lambda_i = self.lambda_max * u_i * A_i
                
                z_i = np.log(t.probabilities + 1e-8)
                z_prime_i = z_i + lambda_i * g_tilde_i
                k_final = np.argmax(z_prime_i)
                
                results[target_qa] = k_final
                if return_diagnostics:
                    diagnostics[target_qa] = self._make_diag(t, len(group)-1, k_N, k_G, u_i, A_i, c_i, a_bar_i, e_i, len(b_ji_list), lambda_i, k_final)
                    
        if return_diagnostics:
            return results, diagnostics, edge_diagnostics
        return results
        
    def _make_diag(self, t, num_neighbors, k_N, k_G, u_i, A_i, c_i, a_bar_i, e_i, num_active=0, lam_eff=0.0, k_final=0):
        return {
            'qa_id': t.qa_id,
            'clip_key': t.clip_key,
            'category': t.category,
            'num_neighbors': num_neighbors,
            'num_active_neighbors': num_active,
            'raw_candidate': k_N,
            'raw_probability': t.probabilities[k_N],
            'target_uncertainty': u_i,
            'graph_candidate': k_G,
            'graph_reliability': A_i,
            'graph_consensus': c_i,
            'graph_source_reliability': a_bar_i,
            'graph_edge_quality': e_i,
            'lambda_effective': lam_eff,
            'intervened': int(k_N != k_final),
            'final_candidate': k_final
        }
