"""Genetic Algorithm (pymoo) that evolves the wiring of a RAM network, plus
selection of a diverse elite ensemble (Jaccard-limited)."""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.core.callback import Callback
from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation
from pymoo.core.problem import ElementwiseProblem
from pymoo.operators.sampling.rnd import BinaryRandomSampling
from pymoo.optimize import minimize

from .config import RAMGA
from .ram import RAMNetwork, learn_tables, table_output


class RAMSubnetEvaluator:
    """Evolve a SINGLE RAM network independently against `target_residual`."""

    def __init__(
        self,
        network: RAMNetwork,
        x_tr: np.ndarray,
        target_residual: np.ndarray,
        folds: List[Tuple[np.ndarray, np.ndarray]],
        cfg_ram: RAMGA,
        alpha_ridge_ram: float,
    ):
        self.network = network
        self.x_tr = x_tr
        self.residual = target_residual
        self.folds = folds
        self.cfg_ram = cfg_ram
        self.alpha_ridge_ram = float(alpha_ridge_ram)
        self.n_bits = network.n_bits

    def feature_set(self, bits: np.ndarray) -> frozenset[int]:
        idx_mat = self.network.decode(np.asarray(bits, dtype=np.uint8))
        return frozenset(int(x) for x in idx_mat.ravel())

    def single_oof_output(self, bits: np.ndarray) -> np.ndarray:
        end = self.network.addresses(np.asarray(bits, dtype=np.uint8), self.x_tr)
        s = np.empty(len(self.residual), dtype=float)
        for a, b in self.folds:
            tables = learn_tables(
                end[a],
                self.residual[a],
                self.network.bits_per_ram,
                float(self.cfg_ram.shrinkage_k),
            )
            s[b] = table_output(tables, end[b])
        return s

    def fitness(self, bits: np.ndarray) -> float:
        s = self.single_oof_output(bits)
        sd = float(s.std())
        if sd <= 1e-8:
            return float(np.mean(self.residual**2)) + 1.0
        z = (s - float(s.mean())) / sd
        n = len(self.residual)
        w = max(0.0, float(np.dot(z, self.residual)) / (n + self.alpha_ridge_ram))
        if w <= 0.0:
            corr = float(np.dot(z, self.residual)) / n
            return float(np.mean(self.residual**2)) + float(
                self.cfg_ram.negative_correlation_penalty
            ) * abs(corr)
        pred = float(self.residual.mean()) + w * z
        return float(np.mean((self.residual - pred) ** 2))

    def subnet_ensemble_outputs(
        self,
        elites_bits: List[np.ndarray],
        x_te: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        k = len(elites_bits)
        s_oof_sum = np.zeros(len(self.residual), dtype=float)
        s_te_sum = np.zeros(len(x_te), dtype=float)
        leader_table = None

        for idx, b in enumerate(elites_bits):
            b_arr = np.asarray(b, dtype=np.uint8)
            s_oof_sum += self.single_oof_output(b_arr)
            end_tr = self.network.addresses(b_arr, self.x_tr)
            tab_full = learn_tables(
                end_tr,
                self.residual,
                self.network.bits_per_ram,
                float(self.cfg_ram.shrinkage_k),
            )
            end_te = self.network.addresses(b_arr, x_te)
            s_te_sum += table_output(tab_full, end_te)
            if idx == 0:
                leader_table = tab_full

        assert leader_table is not None
        return s_oof_sum / k, s_te_sum / k, leader_table


class HallOfFameArchive(Callback):
    def __init__(self, top_per_generation: int):
        super().__init__()
        self.top_per_generation = int(top_per_generation)
        self.candidates: List[Tuple[float, np.ndarray]] = []
        self.best_fitness_by_generation: List[float] = []

    def notify(self, algorithm) -> None:
        pop = algorithm.pop
        f_vals = pop.get("F").ravel()
        x_vals = pop.get("X")
        generation_best = float(np.min(f_vals))
        if self.best_fitness_by_generation:
            generation_best = min(generation_best, self.best_fitness_by_generation[-1])
        self.best_fitness_by_generation.append(generation_best)
        order = np.argsort(f_vals)[: self.top_per_generation]
        for idx in order:
            self.candidates.append(
                (float(f_vals[idx]), x_vals[idx].astype(np.uint8).copy())
            )


class UniformCrossover(Crossover):
    def __init__(self, prob_crossover: float):
        super().__init__(n_parents=2, n_offsprings=2, prob=float(prob_crossover))

    def _do(self, problem, x, random_state=None, **kwargs):
        rng = random_state if random_state is not None else np.random
        parent1, parent2 = x[0].astype(bool), x[1].astype(bool)
        pick_mask = rng.random(parent1.shape) < 0.5
        return np.stack(
            [
                np.where(pick_mask, parent1, parent2),
                np.where(pick_mask, parent2, parent1),
            ]
        )


class BitFlipMutation(Mutation):
    def __init__(self, prob_bit: float):
        super().__init__(prob=1.0)
        self.prob_bit = float(prob_bit)

    def _do(self, problem, x, random_state=None, **kwargs):
        rng = random_state if random_state is not None else np.random
        x = np.asarray(x, dtype=bool)
        return x ^ (rng.random(x.shape) < self.prob_bit)


class RAMSubnetProblem(ElementwiseProblem):
    def __init__(self, evaluator: RAMSubnetEvaluator):
        super().__init__(
            n_var=evaluator.n_bits,
            n_obj=1,
            xl=np.zeros(evaluator.n_bits),
            xu=np.ones(evaluator.n_bits),
            vtype=bool,
        )
        self.evaluator = evaluator

    def _evaluate(self, x, out, *args, **kwargs):
        out["F"] = self.evaluator.fitness(np.asarray(x, dtype=np.uint8))


def jaccard_similarity(set_a: frozenset[int], set_b: frozenset[int]) -> float:
    merged = len(set_a | set_b)
    return (len(set_a & set_b) / merged) if merged > 0 else 1.0


def evolve_subnet_ensemble(
    evaluator: RAMSubnetEvaluator, seed: int, cfg_ram: RAMGA
) -> Tuple[List[np.ndarray], List[float], float, List[float]]:
    top_k = int(cfg_ram.top_k_ensemble)
    max_jaccard = float(cfg_ram.max_jaccard_ensemble)
    max_jaccard_fb = float(cfg_ram.max_jaccard_fallback)

    hof = HallOfFameArchive(top_per_generation=cfg_ram.hof_top_per_generation)
    algorithm = GA(
        pop_size=int(cfg_ram.population_size),
        sampling=BinaryRandomSampling(),
        crossover=UniformCrossover(cfg_ram.crossover_rate),
        mutation=BitFlipMutation(float(cfg_ram.bit_mutation_factor) / evaluator.n_bits),
        eliminate_duplicates=True,
    )
    res = minimize(
        RAMSubnetProblem(evaluator),
        algorithm,
        ("n_gen", int(cfg_ram.n_generations)),
        seed=seed,
        callback=hof,
        verbose=False,
    )

    pop = res.pop
    f_final = pop.get("F").ravel()
    x_final = pop.get("X")
    all_candidates = list(hof.candidates) + [
        (float(f_final[i]), x_final[i].astype(np.uint8)) for i in range(len(f_final))
    ]
    all_candidates.sort(key=lambda item: item[0])

    elites_bits: List[np.ndarray] = []
    elites_fitness: List[float] = []
    elites_sets: List[frozenset[int]] = []
    pairwise_jaccards: List[float] = []

    for fit_val, cand_bits in all_candidates:
        fset = evaluator.feature_set(cand_bits)
        if not elites_sets:
            elites_bits.append(cand_bits)
            elites_fitness.append(fit_val)
            elites_sets.append(fset)
        else:
            sims = [jaccard_similarity(fset, s_prev) for s_prev in elites_sets]
            if max(sims) <= max_jaccard:
                elites_bits.append(cand_bits)
                elites_fitness.append(fit_val)
                elites_sets.append(fset)
                pairwise_jaccards.extend(sims)
        if len(elites_bits) >= top_k:
            break

    if len(elites_bits) < top_k:
        for fit_val, cand_bits in all_candidates:
            fset = evaluator.feature_set(cand_bits)
            sims = [jaccard_similarity(fset, s_prev) for s_prev in elites_sets]
            if max(sims) <= max_jaccard_fb and fset not in elites_sets:
                elites_bits.append(cand_bits)
                elites_fitness.append(fit_val)
                elites_sets.append(fset)
                pairwise_jaccards.extend(sims)
            if len(elites_bits) >= top_k:
                break

    mean_jaccard = float(np.mean(pairwise_jaccards)) if pairwise_jaccards else 0.0
    return (
        elites_bits,
        elites_fitness,
        mean_jaccard,
        hof.best_fitness_by_generation,
    )


@dataclass
class RAMSubnetFit:
    """Fitted subnet and its cross-validated and held-out outputs."""

    n_elites: int
    oof_output: np.ndarray
    test_output: np.ndarray
    fitness: List[float]
    mean_jaccard: float
    leader_table: np.ndarray
    leader_indices: np.ndarray
    fitness_history: List[float]


def fit_ram_subnet(
    network: RAMNetwork,
    name: str,
    x_train: np.ndarray,
    target_residual: np.ndarray,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    cfg_ram: RAMGA,
    alpha_ridge_ram: float,
    seed: int,
    x_test: Optional[np.ndarray] = None,
) -> RAMSubnetFit:
    """Evolve and fit one RAM ensemble for both CV and inference callers."""
    evaluator = RAMSubnetEvaluator(
        network,
        x_train,
        target_residual,
        folds,
        cfg_ram,
        alpha_ridge_ram,
    )
    elites, fitness, mean_jaccard, history = evolve_subnet_ensemble(
        evaluator, seed, cfg_ram
    )
    if not elites:
        raise RuntimeError(f"Evolution returned no elites for {name}.")

    if x_test is None:
        x_test = np.empty((0, x_train.shape[1]), dtype=x_train.dtype)
    oof_output, test_output, leader_table = evaluator.subnet_ensemble_outputs(
        elites, x_test
    )
    return RAMSubnetFit(
        n_elites=len(elites),
        oof_output=oof_output,
        test_output=test_output,
        fitness=fitness,
        mean_jaccard=mean_jaccard,
        leader_table=leader_table,
        leader_indices=network.decode(elites[0]),
        fitness_history=history,
    )


def random_wiring_ensemble(
    evaluator: RAMSubnetEvaluator, seed: int, cfg_ram: RAMGA
) -> Tuple[List[np.ndarray], List[float]]:
    """Control without evolution: `top_k` random genomes, no selection.

    Used as an ablation to show that the *evolved* wiring (and not merely the
    RAM architecture) carries the predictive signal.
    """
    rng = np.random.default_rng(seed)
    elites = [
        rng.integers(0, 2, evaluator.n_bits).astype(np.uint8)
        for _ in range(int(cfg_ram.top_k_ensemble))
    ]
    return elites, [evaluator.fitness(b) for b in elites]


def fit_random_subnet(
    network: RAMNetwork,
    x_train: np.ndarray,
    target_residual: np.ndarray,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    cfg_ram: RAMGA,
    alpha_ridge_ram: float,
    seed: int,
    x_test: np.ndarray,
) -> RAMSubnetFit:
    evaluator = RAMSubnetEvaluator(
        network, x_train, target_residual, folds, cfg_ram, alpha_ridge_ram
    )
    elites, fitness = random_wiring_ensemble(evaluator, seed, cfg_ram)
    oof, te, leader_table = evaluator.subnet_ensemble_outputs(elites, x_test)
    return RAMSubnetFit(
        n_elites=len(elites),
        oof_output=oof,
        test_output=te,
        fitness=fitness,
        mean_jaccard=float("nan"),
        leader_table=leader_table,
        leader_indices=network.decode(elites[0]),
        fitness_history=[],
    )
