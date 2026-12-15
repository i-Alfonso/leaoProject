"""Implementación de LEAO (Local Entropy-Adversarial Oversampling).

Referencia: L. Tao, "Local entropy-adversarial oversampling for imbalanced datasets",
Neurocomputing 661 (2026) 131959.

Correspondencia con el artículo:

- Ec. (1): entropía local                   -> ``probability.binary_entropy``
- Ec. (2): función adversarial ``L(x)``     -> :func:`adversarial_objective`
- Ec. (3): gradiente ``∇x L``               -> :func:`adversarial_gradient`
- Ec. (4): actualización por descenso       -> :meth:`LEAO._optimize`
- Ec. (5): pesos de muestreo                -> :func:`entropy_weights`
- Ec. (6): número de sintéticos por semilla -> :func:`allocate_counts`
- Algoritmo 1                               -> :meth:`LEAO.fit_resample`

Decisiones de implementación donde el artículo es ambiguo (ver ``Plan/plan_proyecto.md``):

1. La entropía usa el signo negativo estándar.
2. ``p(x)`` se estima fuera de muestra (out-of-bag para Bagging).
3. El punto inicial es la semilla más una perturbación muy pequeña, porque en
   ``x = x_min`` la Ec. (3) divide entre ``d_M = 0``. La perturbación es nula en los
   atributos constantes, donde ``S⁻¹`` es enorme y el gradiente explotaría.
4. Si la optimización se detiene antes de alcanzar ``L <= 0`` (parada aleatoria o fin
   de iteraciones), el sintético es la posición actual.
5. ``L`` se evalúa en la posición ya actualizada ``x^{t+1}``.
6. La parada aleatoria se evalúa al inicio de cada iteración, como en el Algoritmo 1
   (línea 19); por ello una fracción ``stop_prob`` de los sintéticos queda en la semilla.
7. Los vecinos mayoritarios de cada semilla se buscan con distancia de Mahalanobis.
8. La covarianza se regulariza (``S + reg·I``) para que siempre sea invertible.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.neighbors import NearestNeighbors
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_X_y

from leao_replica.probability import ProbMethod, binary_entropy, estimate_minority_probability

STOP_EQUILIBRIUM = "equilibrium"
STOP_RANDOM = "random_stop"
STOP_MAX_ITERS = "max_iters"

_MIN_DISTANCE = 1e-12


# --------------------------------------------------------------------------------------
# Funciones matemáticas (vectorizadas: cada fila es un par semilla/vecino independiente)
# --------------------------------------------------------------------------------------
def mahalanobis_rows(X: np.ndarray, C: np.ndarray, S_inv: np.ndarray) -> np.ndarray:
    """Distancia de Mahalanobis fila a fila entre ``X[i]`` y ``C[i]``."""
    diff = X - C
    sq = np.einsum("ij,jk,ik->i", diff, S_inv, diff)
    return np.sqrt(np.maximum(sq, 0.0))


def adversarial_objective(
    X: np.ndarray,
    X_min: np.ndarray,
    X_maj: np.ndarray,
    h_min: np.ndarray,
    h_maj: np.ndarray,
    alpha: float,
    S_inv: np.ndarray,
) -> np.ndarray:
    """Función adversarial de entropía, Ec. (2).

    ``L(x) = H(x_min)·exp(-α d_M(x, x_min)) - H(x_maj)·exp(-α d_M(x, x_maj))``
    """
    d_min = mahalanobis_rows(X, X_min, S_inv)
    d_maj = mahalanobis_rows(X, X_maj, S_inv)
    return h_min * np.exp(-alpha * d_min) - h_maj * np.exp(-alpha * d_maj)


def adversarial_gradient(
    X: np.ndarray,
    X_min: np.ndarray,
    X_maj: np.ndarray,
    h_min: np.ndarray,
    h_maj: np.ndarray,
    alpha: float,
    S_inv: np.ndarray,
) -> np.ndarray:
    """Gradiente de la función adversarial respecto a ``x``, Ec. (3)."""
    diff_min = X - X_min
    diff_maj = X - X_maj
    d_min = np.maximum(mahalanobis_rows(X, X_min, S_inv), _MIN_DISTANCE)
    d_maj = np.maximum(mahalanobis_rows(X, X_maj, S_inv), _MIN_DISTANCE)
    coef_min = -alpha * h_min * np.exp(-alpha * d_min) / d_min
    coef_maj = alpha * h_maj * np.exp(-alpha * d_maj) / d_maj
    # S_inv es simétrica, así que (S_inv @ diff.T).T == diff @ S_inv.
    return coef_min[:, None] * (diff_min @ S_inv) + coef_maj[:, None] * (diff_maj @ S_inv)


def entropy_weights(entropy_min: np.ndarray) -> np.ndarray:
    """Pesos de muestreo normalizados por entropía, Ec. (5).

    Si todas las entropías son cero, se usan pesos uniformes.
    """
    entropy_min = np.asarray(entropy_min, dtype=float)
    total = entropy_min.sum()
    if total <= 0:
        return np.full(entropy_min.shape, 1.0 / entropy_min.size)
    return entropy_min / total


def allocate_counts(weights: np.ndarray, n_total: int) -> np.ndarray:
    """Número entero de sintéticos por semilla, Ec. (6).

    Se usa el método del mayor residuo para que la suma sea exactamente ``n_total``.
    """
    raw = np.asarray(weights, dtype=float) * n_total
    counts = np.floor(raw).astype(int)
    remainder = n_total - counts.sum()
    if remainder > 0:
        order = np.argsort(-(raw - counts), kind="stable")
        counts[order[:remainder]] += 1
    return counts


def regularized_inverse_covariance(X: np.ndarray, reg: float = 1e-6) -> np.ndarray:
    """Inversa de la matriz de covarianza con regularización de Tikhonov."""
    n_features = X.shape[1]
    S = np.atleast_2d(np.cov(X, rowvar=False))
    return np.linalg.inv(S + reg * np.eye(n_features))


# --------------------------------------------------------------------------------------
# Muestreador
# --------------------------------------------------------------------------------------
class LEAO(BaseEstimator):
    """Sobremuestreo adversarial basado en entropía local (LEAO).

    Compatible con la interfaz ``fit_resample`` de imbalanced-learn, por lo que puede
    usarse dentro de ``imblearn.pipeline.Pipeline``.

    Parameters
    ----------
    n_iters : int
        Máximo de iteraciones de descenso por sintético (``iters`` en el artículo).
    alpha : float
        Factor de decaimiento de la función adversarial.
    k_neighbors : int
        Vecinos mayoritarios considerados para cada semilla minoritaria.
    stop_prob : float
        Probabilidad de detener la optimización al inicio de cada iteración.
    prob_method : {"bagging", "knn", "logistic", "naive_bayes"}
        Método para estimar ``p(x)``.
    step_range : tuple[float, float]
        Intervalo del que se muestrea uniformemente el paso ``η`` de cada sintético.
    eps : float
        Constante de estabilidad de la entropía.
    init_jitter : float
        Escala de la perturbación inicial, en unidades de desviación estándar de cada
        atributo (nula en atributos constantes).
    covariance_reg : float
        Regularización de la covarianza.
    record_trajectories : bool
        Si es ``True``, guarda la trayectoria de cada sintético en ``trajectories_``.
    random_state : int, Generator o None
        Semilla para reproducibilidad.

    Attributes
    ----------
    minority_label_, majority_label_ : etiquetas de las clases.
    entropy_ : array (n,)
        Entropía local de todas las instancias de entrenamiento.
    sampling_weights_ : array (n_min,)
        Pesos de las semillas minoritarias, Ec. (5).
    n_synthetic_per_seed_ : array (n_min,)
        Sintéticos asignados a cada semilla, Ec. (6).
    synthetic_samples_ : array (n_new, d)
        Instancias sintéticas generadas.
    seed_indices_, partner_indices_ : array (n_new,)
        Índices (en ``X``) de la semilla y del vecino mayoritario de cada sintético.
    steps_ : array (n_new,)
        Paso ``η`` asignado a cada sintético.
    n_steps_taken_ : array (n_new,)
        Actualizaciones de gradiente realizadas por cada sintético.
    stop_reasons_ : array (n_new,) de str
        ``"equilibrium"``, ``"random_stop"`` o ``"max_iters"``.
    trajectories_ : array (n_new, n_iters + 1, d) o None
        Posiciones por iteración (``NaN`` tras detenerse).
    """

    def __init__(
        self,
        n_iters: int = 50,
        alpha: float = 1.0,
        k_neighbors: int = 3,
        stop_prob: float = 0.3,
        prob_method: ProbMethod = "bagging",
        step_range: tuple[float, float] = (0.01, 0.5),
        eps: float = 1e-6,
        init_jitter: float = 1e-3,
        covariance_reg: float = 1e-6,
        record_trajectories: bool = False,
        random_state: int | np.random.Generator | None = None,
    ) -> None:
        self.n_iters = n_iters
        self.alpha = alpha
        self.k_neighbors = k_neighbors
        self.stop_prob = stop_prob
        self.prob_method = prob_method
        self.step_range = step_range
        self.eps = eps
        self.init_jitter = init_jitter
        self.covariance_reg = covariance_reg
        self.record_trajectories = record_trajectories
        self.random_state = random_state

    # ------------------------------------------------------------------ API pública
    def fit_resample(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Genera instancias minoritarias hasta igualar el tamaño de las clases.

        Returns
        -------
        X_resampled : array (n + n_new, d)
        y_resampled : array (n + n_new,)
        """
        self._validate_params()
        X, y = check_X_y(X, y, dtype=float)
        rng = check_random_state(self.random_state)

        labels, counts = np.unique(y, return_counts=True)
        if labels.size != 2:
            raise ValueError(
                f"LEAO solo admite problemas binarios; se recibieron {labels.size} clases."
            )
        self.minority_label_ = labels[np.argmin(counts)]
        self.majority_label_ = labels[np.argmax(counts)]

        min_idx = np.flatnonzero(y == self.minority_label_)
        maj_idx = np.flatnonzero(y == self.majority_label_)
        n_new = maj_idx.size - min_idx.size

        # Algoritmo 1, líneas 3-7: covarianza y entropía de cada instancia.
        S_inv = regularized_inverse_covariance(X, self.covariance_reg)
        proba = estimate_minority_probability(
            X, y, self.minority_label_, method=self.prob_method, random_state=rng
        )
        self.entropy_ = binary_entropy(proba, self.eps)

        # Algoritmo 1, líneas 8-10: pesos y número de sintéticos por semilla.
        self.sampling_weights_ = entropy_weights(self.entropy_[min_idx])
        self.n_synthetic_per_seed_ = allocate_counts(self.sampling_weights_, n_new)

        if n_new == 0:
            self._set_empty_results(X.shape[1])
            return X.copy(), y.copy()

        # Algoritmo 1, líneas 11-13: semilla y vecino mayoritario de cada sintético.
        seed_idx = np.repeat(min_idx, self.n_synthetic_per_seed_)
        partner_idx = self._sample_majority_partners(X, seed_idx, maj_idx, S_inv, rng)

        # Algoritmo 1, líneas 14-26: optimización de la función adversarial.
        X_new = self._optimize(X, seed_idx, partner_idx, S_inv, rng)

        self.seed_indices_ = seed_idx
        self.partner_indices_ = partner_idx
        self.synthetic_samples_ = X_new

        X_res = np.vstack([X, X_new])
        y_res = np.concatenate([y, np.full(n_new, self.minority_label_, dtype=y.dtype)])
        return X_res, y_res

    # ------------------------------------------------------------------ internos
    def _validate_params(self) -> None:
        if self.n_iters < 1:
            raise ValueError("n_iters debe ser >= 1.")
        if self.alpha <= 0:
            raise ValueError("alpha debe ser > 0.")
        if self.k_neighbors < 1:
            raise ValueError("k_neighbors debe ser >= 1.")
        if not 0.0 <= self.stop_prob < 1.0:
            raise ValueError("stop_prob debe estar en [0, 1).")
        low, high = self.step_range
        if not 0.0 < low <= high:
            raise ValueError("step_range debe cumplir 0 < low <= high.")

    def _sample_majority_partners(
        self,
        X: np.ndarray,
        seed_idx: np.ndarray,
        maj_idx: np.ndarray,
        S_inv: np.ndarray,
        rng: np.random.RandomState,
    ) -> np.ndarray:
        """Elige al azar uno de los ``k`` vecinos mayoritarios (Mahalanobis) de cada semilla."""
        # Con S_inv = L·Lᵀ, la distancia euclidiana entre filas de X·L es la de Mahalanobis.
        whitening = np.linalg.cholesky(S_inv)
        Z = X @ whitening
        k = min(self.k_neighbors, maj_idx.size)
        nn = NearestNeighbors(n_neighbors=k).fit(Z[maj_idx])
        unique_seeds, inverse = np.unique(seed_idx, return_inverse=True)
        _, neigh = nn.kneighbors(Z[unique_seeds])
        choice = rng.randint(0, k, size=seed_idx.size)
        return maj_idx[neigh[inverse, choice]]

    def _optimize(
        self,
        X: np.ndarray,
        seed_idx: np.ndarray,
        partner_idx: np.ndarray,
        S_inv: np.ndarray,
        rng: np.random.RandomState,
    ) -> np.ndarray:
        """Descenso de gradiente vectorizado sobre todos los sintéticos a la vez."""
        n_new, n_features = seed_idx.size, X.shape[1]
        X_min, X_maj = X[seed_idx], X[partner_idx]
        h_min, h_maj = self.entropy_[seed_idx], self.entropy_[partner_idx]

        # La perturbación es proporcional a la desviación de cada atributo. En atributos
        # constantes es cero: perturbarlos haría explotar el gradiente, porque S⁻¹ es
        # enorme en una dirección sin varianza.
        scale = X.std(axis=0)
        x = X_min + self.init_jitter * scale * rng.standard_normal((n_new, n_features))

        steps = rng.uniform(*self.step_range, size=n_new)
        active = np.ones(n_new, dtype=bool)
        reasons = np.full(n_new, STOP_MAX_ITERS, dtype=object)
        n_taken = np.zeros(n_new, dtype=int)

        trajectories = None
        if self.record_trajectories:
            trajectories = np.full((n_new, self.n_iters + 1, n_features), np.nan)
            trajectories[:, 0] = x

        for t in range(self.n_iters):
            # Línea 19: parada aleatoria antes de actualizar.
            random_stop = active & (rng.random_sample(n_new) < self.stop_prob)
            reasons[random_stop] = STOP_RANDOM
            active &= ~random_stop
            ai = np.flatnonzero(active)
            if ai.size == 0:
                break

            # Línea 20: x^{t+1} = x^t - η ∇x L.
            grad = adversarial_gradient(
                x[ai], X_min[ai], X_maj[ai], h_min[ai], h_maj[ai], self.alpha, S_inv
            )
            x[ai] -= steps[ai, None] * grad
            n_taken[ai] += 1
            if trajectories is not None:
                trajectories[ai, t + 1] = x[ai]

            # Líneas 21-23: se detiene al alcanzar el equilibrio L <= 0.
            objective = adversarial_objective(
                x[ai], X_min[ai], X_maj[ai], h_min[ai], h_maj[ai], self.alpha, S_inv
            )
            reached = ai[objective <= 0]
            reasons[reached] = STOP_EQUILIBRIUM
            active[reached] = False

        self.steps_ = steps
        self.n_steps_taken_ = n_taken
        self.stop_reasons_ = reasons.astype(str)
        self.trajectories_ = trajectories
        return x

    def _set_empty_results(self, n_features: int) -> None:
        empty_int = np.empty(0, dtype=int)
        self.seed_indices_ = empty_int
        self.partner_indices_ = empty_int
        self.synthetic_samples_ = np.empty((0, n_features))
        self.steps_ = np.empty(0)
        self.n_steps_taken_ = empty_int
        self.stop_reasons_ = np.empty(0, dtype=str)
        self.trajectories_ = None
