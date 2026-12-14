# Quantum_Kaplan_Meier 



# ============================================================
# Quantum_Kaplan_Meier_V1.py
#
# Quantum Kaplan-Meier V1
#
# Product-Limit Survival Estimation
# Right-Censored Waiting Intervals
# Conditional Recurrence Distribution
# Quantum Survival Interference
# Shared Latent Regime
# Convex Hull MAP Decoder
#
# LOTO 7/39
#
# Python 3.11.13
# Qiskit 1.4.4
# Apple M1 Pro - 16 GB RAM
#
# Lokalna kvantna simulacija.
#
# Svaki CSV se obradjuje zasebno.
# Redosled: od najstarijeg do najnovijeg kola.
#
# Osnovna ideja:
#
# - vreme cekanja do ponovnog pojavljivanja
# - zavrseni intervali izmedju pojavljivanja
# - desno cenzurisani nezavrseni intervali
# - diskretna Kaplan-Meier procena
# - uslovna verovatnoca pojavljivanja u NEXT kolu
# - kvantna interferencija raspodela
#
# ============================================================

import random
import csv
import math

from pathlib import Path
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


random.seed(39)
np.random.seed(39)


# ============================================================
# 1. KONFIGURACIJA
# ============================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_2990.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_plus_1746.csv"),
)



N = 39
K = 7

MAX_RUN = 4

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

DETAILS = False

EPS = 1.0e-12
TOL = 1.0e-9

# Stabilizacija zajednicke krive cekanja.
#
# Zajednicka procena se objedinjuje sa empirijskom
# stopom zavrsavanja svih poznatih intervala.

GLOBAL_STRENGTH = 32.0

# Jacina kvantnog objedinjavanja lokalnih i
# zajednickih Kaplan-Meier procena.

POOLING_GRID = (
    8.0,
    32.0,
    128.0,
    512.0,
)

# Relativna faza amplituda.

PHASE_GRID = (
    0.0,
    math.pi / 4.0,
    math.pi / 2.0,
)

# Relativni doprinos individualnog procesa.
# Drugi proces dobija preostalu masu.

REGIME_GRID = (
    0.15,
    0.35,
    0.50,
    0.65,
    0.85,
)

# Broj lokalnih kvantnih konteksta po grupi.

QUANTUM_BATCH = 2048


# ============================================================
# 2. STRUKTURE PODATAKA
# ============================================================

@dataclass(frozen=True)
class Parameters:

    pooling: float
    phase: float
    regime_weight: float


@dataclass
class SurvivalFeatures:

    individual_risk: np.ndarray
    individual_events: np.ndarray

    conditional_risk: np.ndarray
    conditional_events: np.ndarray

    pooled_hazard: np.ndarray

    waiting_age: np.ndarray
    previous_interval: np.ndarray


@dataclass
class Result:

    filename: str
    parameters: Parameters

    validation_nll: float
    test_nll: float

    prediction: tuple
    log_probability: float

    individual: np.ndarray
    conditional: np.ndarray

    waiting_age: np.ndarray


# ============================================================
# 3. UCITAVANJE CSV-a
# ============================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV nije pronadjen: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as handle:

        sample = handle.read(8192)
        handle.seek(0)

        try:

            dialect = csv.Sniffer().sniff(
                sample,
                delimiters=",;\t|"
            )

            reader = csv.reader(
                handle,
                dialect
            )

        except csv.Error:

            reader = csv.reader(
                handle,
                delimiter=","
            )

        for line_number, row in enumerate(
            reader,
            start=1
        ):

            if not row:
                continue

            if all(not item.strip() for item in row):
                continue

            if len(row) == 1:

                row = row[0].strip().split()

            if len(row) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    f"ocekivano 7 brojeva, dobijeno {len(row)}."
                )

            values = []

            try:

                for item in row:

                    value = float(item.strip())

                    if not math.isfinite(value):
                        raise ValueError

                    if not value.is_integer():
                        raise ValueError

                    values.append(int(value))

            except ValueError as exc:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravna numericka vrednost."
                ) from exc

            if len(set(values)) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "ponovljen broj."
                )

            if min(values) < 1 or max(values) > N:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "broj izvan opsega 1-39."
                )

            rows.append(sorted(values))

    if len(rows) < 100:

        raise ValueError(
            f"{path.name}: premalo istorijskih kola."
        )

    return np.asarray(
        rows,
        dtype=np.int16
    )


def encode_draws(draws):

    states = np.zeros(
        (len(draws), N),
        dtype=np.int8
    )

    states[
        np.arange(len(draws))[:, None],
        draws - 1
    ] = 1

    if not np.all(
        states.sum(axis=1) == K
    ):

        raise ArithmeticError(
            "Neispravno kodiranje kombinacija."
        )

    return states


def chronological_split(length):

    train_end = int(
        length * TRAIN_RATIO
    )

    validation_end = int(
        length *
        (TRAIN_RATIO + VALIDATION_RATIO)
    )

    if not (
        2 < train_end
        < validation_end
        < length
    ):

        raise ValueError(
            "Neispravna hronoloska podela."
        )

    return train_end, validation_end


# ============================================================
# 4. KAPLAN-MEIER ESTIMATOR
#
# Za diskretno vreme d:
#
# R(d) = broj intervala koji su dostigli vreme d
# D(d) = broj intervala zavrsenih u vremenu d
#
# h(d) = D(d) / R(d)
#
# S(d) = proizvod_u<=d [1 - h(u)]
#
# Uslovna verovatnoca povratka:
#
# P(T=d | T>=d) = h(d)
#
# Desno cenzurisani interval doprinosi skupu rizika
# samo do poslednjeg stvarno posmatranog vremena.
# ============================================================

def kaplan_meier_curve(
    risk,
    events
):

    risk = np.asarray(
        risk,
        dtype=np.float64
    )

    events = np.asarray(
        events,
        dtype=np.float64
    )

    if risk.shape != events.shape:

        raise ValueError(
            "Neuskladjeni skupovi rizika i dogadjaja."
        )

    if np.any(risk < 0.0):

        raise ArithmeticError(
            "Negativan skup rizika."
        )

    if np.any(events < 0.0):

        raise ArithmeticError(
            "Negativan broj dogadjaja."
        )

    if np.any(events > risk):

        raise ArithmeticError(
            "Broj dogadjaja prelazi skup rizika."
        )

    hazard = np.divide(
        events,
        risk,
        out=np.zeros_like(events),
        where=risk > 0.0
    )

    survival = np.cumprod(
        1.0 - hazard
    )

    if np.any(
        np.diff(survival) > TOL
    ):

        raise ArithmeticError(
            "Kriva prezivljavanja nije monotona."
        )

    return survival, hazard


# ============================================================
# 5. INKREMENTALNA ANALIZA VREMENA CEKANJA
#
# Za svaki broj cuvamo:
#
# - poslednje poznato pojavljivanje
# - prethodni zavrseni interval cekanja
# - individualne skupove rizika
# - individualne dogadjaje
# - uslovne skupove rizika
# - uslovne dogadjaje
#
# Uslovni proces koristi prethodnu duzinu cekanja
# kao kontekst narednog intervala.
#
# Nepoznati pocetak prvog intervala se ne izmislja.
# ============================================================

class KaplanMeierHistory:

    def __init__(self, maximum_time):

        self.maximum_time = maximum_time

        self.time = 0

        self.last_seen = np.full(
            N,
            -1,
            dtype=np.int64
        )

        self.previous_interval = np.full(
            N,
            -1,
            dtype=np.int64
        )

        self.individual_risk = np.zeros(
            (
                N,
                maximum_time + 2
            ),
            dtype=np.int64
        )

        self.individual_events = np.zeros_like(
            self.individual_risk
        )

        self.global_risk = np.zeros(
            maximum_time + 2,
            dtype=np.int64
        )

        self.global_events = np.zeros_like(
            self.global_risk
        )

        # Redak recnik.
        # Kljuc: (prethodni interval, trenutna starost).

        self.conditional_risk = {}

        self.conditional_events = {}

        self.total_risk = 0
        self.total_events = 0

    def update(self, draw):

        draw = np.asarray(
            draw,
            dtype=np.int8
        )

        if draw.shape != (N,):

            raise ValueError(
                "Neispravna dimenzija kola."
            )

        if draw.sum() != K:

            raise ValueError(
                "Kolo nema sedam brojeva."
            )

        known = self.last_seen >= 0

        indices = np.flatnonzero(
            known
        )

        ages = (
            self.time
            -
            self.last_seen[indices]
        )

        if np.any(ages <= 0):

            raise ArithmeticError(
                "Neispravna starost intervala."
            )

        if np.any(
            ages > self.maximum_time
        ):

            raise ArithmeticError(
                "Prekoracena istorijska duzina."
            )

        # Svaki poznati interval dostigao je
        # upravo posmatranu starost.

        self.individual_risk[
            indices,
            ages
        ] += 1

        np.add.at(
            self.global_risk,
            ages,
            1
        )

        self.total_risk += len(indices)

        # Dogadjaj nastaje samo kada se broj pojavi.

        observed = (
            draw[indices] == 1
        )

        event_indices = indices[
            observed
        ]

        event_ages = ages[
            observed
        ]

        self.individual_events[
            event_indices,
            event_ages
        ] += 1

        np.add.at(
            self.global_events,
            event_ages,
            1
        )

        self.total_events += len(
            event_indices
        )

        # Uslovna kriva prema prethodnom zavrsenom
        # intervalu istog broja.

        for number, age in zip(
            indices,
            ages
        ):

            previous = int(
                self.previous_interval[number]
            )

            if previous < 1:
                continue

            key = (
                previous,
                int(age)
            )

            self.conditional_risk[key] = (
                self.conditional_risk.get(
                    key,
                    0
                )
                +
                1
            )

            if draw[number] == 1:

                self.conditional_events[key] = (
                    self.conditional_events.get(
                        key,
                        0
                    )
                    +
                    1
                )

        # Tek nakon obrade dogadjaja novi zavrseni
        # interval postaje istorijski kontekst.

        self.previous_interval[
            event_indices
        ] = event_ages

        appeared = np.flatnonzero(
            draw
        )

        self.last_seen[
            appeared
        ] = self.time

        self.time += 1

    def features(self):

        if self.total_risk <= 0:

            raise ArithmeticError(
                "Nema poznatih intervala cekanja."
            )

        if not (
            0 < self.total_events < self.total_risk
        ):

            raise ArithmeticError(
                "Nedovoljna varijacija istorijskih dogadjaja."
            )

        known = self.last_seen >= 0

        # Ako je poslednje pojavljivanje bilo
        # u neposredno prethodnom kolu, sledeca
        # moguca duzina intervala je 1.

        ages = np.where(
            known,
            self.time - self.last_seen,
            1
        ).astype(np.int64)

        rows = np.arange(
            N,
            dtype=np.int64
        )

        individual_risk = (
            self.individual_risk[
                rows,
                ages
            ].astype(np.float64)
        )

        individual_events = (
            self.individual_events[
                rows,
                ages
            ].astype(np.float64)
        )

        individual_risk[~known] = 0.0

        individual_events[~known] = 0.0

        conditional_risk = np.zeros(
            N,
            dtype=np.float64
        )

        conditional_events = np.zeros(
            N,
            dtype=np.float64
        )

        for number in range(N):

            previous = int(
                self.previous_interval[number]
            )

            if previous < 1:
                continue

            key = (
                previous,
                int(ages[number])
            )

            conditional_risk[number] = (
                self.conditional_risk.get(
                    key,
                    0
                )
            )

            conditional_events[number] = (
                self.conditional_events.get(
                    key,
                    0
                )
            )

        # Empirijska globalna stopa zavrsavanja intervala.

        global_rate = (
            self.total_events
            /
            self.total_risk
        )

        pooled_hazard = (
            self.global_events[ages]
            +
            GLOBAL_STRENGTH * global_rate
        ) / (
            self.global_risk[ages]
            +
            GLOBAL_STRENGTH
        )

        # Za broj bez poznatog prethodnog pojavljivanja
        # ne pretpostavljamo izmisljenu starost intervala.

        pooled_hazard[~known] = global_rate

        if np.any(
            individual_events > individual_risk
        ):

            raise ArithmeticError(
                "Neispravna individualna evidencija rizika."
            )

        if np.any(
            conditional_events > conditional_risk
        ):

            raise ArithmeticError(
                "Neispravna uslovna evidencija rizika."
            )

        if np.any(
            (pooled_hazard <= 0.0)
            |
            (pooled_hazard >= 1.0)
        ):

            raise ArithmeticError(
                "Neispravna zajednicka procena hazarda."
            )

        return SurvivalFeatures(
            individual_risk=individual_risk,
            individual_events=individual_events,
            conditional_risk=conditional_risk,
            conditional_events=conditional_events,
            pooled_hazard=pooled_hazard,
            waiting_age=np.where(
                known,
                ages - 1,
                -1
            ),
            previous_interval=(
                self.previous_interval.copy()
            )
        )

    def verify_history(self):

        if not np.array_equal(
            self.individual_risk.sum(axis=0),
            self.global_risk
        ):

            raise ArithmeticError(
                "Individualni i globalni rizici se razlikuju."
            )

        if not np.array_equal(
            self.individual_events.sum(axis=0),
            self.global_events
        ):

            raise ArithmeticError(
                "Individualni i globalni dogadjaji se razlikuju."
            )

        if int(
            self.global_risk.sum()
        ) != self.total_risk:

            raise ArithmeticError(
                "Ukupan rizik nije ispravan."
            )

        if int(
            self.global_events.sum()
        ) != self.total_events:

            raise ArithmeticError(
                "Ukupan broj dogadjaja nije ispravan."
            )

        kaplan_meier_curve(
            self.global_risk[1:],
            self.global_events[1:]
        )

        for number in range(N):

            kaplan_meier_curve(
                self.individual_risk[
                    number,
                    1:
                ],
                self.individual_events[
                    number,
                    1:
                ]
            )


# ============================================================
# 6. HRONOLOSKA PRIPREMA UZORAKA
#
# Za svaki ciljni trenutak t:
#
# 1. Racunaju se karakteristike iz kola 0,...,t-1.
# 2. Karakteristike se cuvaju.
# 3. Tek tada se obradjuje stvarni rezultat kola t.
#
# Poslednji red karakteristika predstavlja NEXT.
# ============================================================

def collect_survival_features(
    states,
    train_end
):

    history = KaplanMeierHistory(
        maximum_time=len(states) + 1
    )

    for draw in states[:train_end]:

        history.update(draw)

    records = []

    for target_index in range(
        train_end,
        len(states)
    ):

        if history.time != target_index:

            raise ArithmeticError(
                "Narusen hronoloski redosled."
            )

        records.append(
            history.features()
        )

        history.update(
            states[target_index]
        )

    # Poslednja raspoloziva informacija za NEXT.

    records.append(
        history.features()
    )

    history.verify_history()

    def stack(attribute):

        return np.stack(
            [
                getattr(record, attribute)
                for record in records
            ],
            axis=0
        )

    return SurvivalFeatures(
        individual_risk=stack(
            "individual_risk"
        ),
        individual_events=stack(
            "individual_events"
        ),
        conditional_risk=stack(
            "conditional_risk"
        ),
        conditional_events=stack(
            "conditional_events"
        ),
        pooled_hazard=stack(
            "pooled_hazard"
        ),
        waiting_age=stack(
            "waiting_age"
        ),
        previous_interval=stack(
            "previous_interval"
        )
    )


def slice_features(
    features,
    start,
    end
):

    return SurvivalFeatures(
        individual_risk=(
            features.individual_risk[start:end]
        ),
        individual_events=(
            features.individual_events[start:end]
        ),
        conditional_risk=(
            features.conditional_risk[start:end]
        ),
        conditional_events=(
            features.conditional_events[start:end]
        ),
        pooled_hazard=(
            features.pooled_hazard[start:end]
        ),
        waiting_age=(
            features.waiting_age[start:end]
        ),
        previous_interval=(
            features.previous_interval[start:end]
        )
    )


# ============================================================
# 7. QISKIT SURVIVAL INTERFEROMETAR
#
# q0 = cekanje / pojavljivanje
# q1 = lokalna / zajednicka procena
# q2 = individualni / uslovni proces
#
# Dodatni qubiti predstavljaju indeks uzorka.
#
# Pocetne amplitude:
#
# lokalna grana:
#
# sqrt(R - D) |cekanje>
# sqrt(D)     |pojavljivanje>
#
# zajednicka grana:
#
# sqrt(lambda * (1-h)) |cekanje>
# sqrt(lambda * h)     |pojavljivanje>
#
# lambda predstavlja jacinu objedinjavanja.
#
# Relativna faza i Hadamardova transformacija
# koherentno kombinuju amplitude procena.
# ============================================================

def build_survival_circuit(phase):

    circuit = QuantumCircuit(3)

    # Relativna faza zajednickog izvora.

    circuit.p(
        float(phase),
        1
    )

    # Koherentno spajanje izvora.

    circuit.h(1)

    return circuit


# ============================================================
# 8. PRIPREMA KVANTNIH AMPLITUDA
#
# Oblik:
#
# [uzorak, proces, izvor, dogadjaj]
#
# proces:
# 0 = individualni Kaplan-Meier
# 1 = uslovni Kaplan-Meier
#
# izvor:
# 0 = lokalni dogadjaji i rizik
# 1 = zajednicka kriva
#
# dogadjaj:
# 0 = nastavak cekanja
# 1 = pojavljivanje
# ============================================================

def prepare_survival_amplitudes(
    risk,
    events,
    pooled_hazard,
    pooling
):

    count = len(risk)

    if count <= 0:

        raise ValueError(
            "Prazna grupa kvantnih konteksta."
        )

    if pooling <= 0.0:

        raise ValueError(
            "Pooling mora biti pozitivan."
        )

    if np.any(events > risk):

        raise ArithmeticError(
            "Dogadjaji prelaze skup rizika."
        )

    if np.any(events < 0.0):

        raise ArithmeticError(
            "Negativni istorijski dogadjaji."
        )

    if np.any(
        (pooled_hazard <= 0.0)
        |
        (pooled_hazard >= 1.0)
    ):

        raise ArithmeticError(
            "Neispravna zajednicka kriva."
        )

    padded_count = (
        1 << (count - 1).bit_length()
    )

    amplitudes = np.zeros(
        (
            padded_count,
            2,
            2,
            2
        ),
        dtype=np.complex128
    )

    denominator = (
        risk + pooling
    )

    # Brojevi koji nastavljaju cekanje.

    amplitudes[
        :count,
        :,
        0,
        0
    ] = np.sqrt(
        (risk - events)
        /
        denominator
    )

    # Brojevi koji se pojavljuju.

    amplitudes[
        :count,
        :,
        0,
        1
    ] = np.sqrt(
        events
        /
        denominator
    )

    # Zajednicka amplituda nastavka cekanja.

    amplitudes[
        :count,
        :,
        1,
        0
    ] = np.sqrt(
        pooling
        *
        (1.0 - pooled_hazard[:, None])
        /
        denominator
    )

    # Zajednicka amplituda pojavljivanja.

    amplitudes[
        :count,
        :,
        1,
        1
    ] = np.sqrt(
        pooling
        *
        pooled_hazard[:, None]
        /
        denominator
    )

    # Normalizacija zajednickog stanja svih konteksta.

    amplitudes /= math.sqrt(
        2.0 * count
    )

    norm = float(
        np.linalg.norm(
            amplitudes.ravel()
        )
    )

    if not math.isclose(
        norm,
        1.0,
        abs_tol=TOL,
        rel_tol=0.0
    ):

        raise ArithmeticError(
            "Pocetno Quantum stanje nije normalizovano."
        )

    return amplitudes


# ============================================================
# 9. DIREKTNA QISKIT PREDIKCIJA HAZARDA
#
# Qiskit izvrsava kvantnu evoluciju.
#
# Postselekcija izvora q1=0 zadrzava
# koherentno kombinovane amplitude.
#
# P(pojavljivanje) =
#
# |A_event|^2 /
# (|A_wait|^2 + |A_event|^2)
#
# Rezultat direktno ulazi u raspodelu NEXT sedmorke.
# ============================================================

def quantum_survival_hazards(
    features,
    pooling,
    phase
):

    shape = features.pooled_hazard.shape

    risk = np.column_stack(
        (
            features.individual_risk.ravel(),
            features.conditional_risk.ravel()
        )
    )

    events = np.column_stack(
        (
            features.individual_events.ravel(),
            features.conditional_events.ravel()
        )
    )

    pooled = (
        features.pooled_hazard.ravel()
    )

    output = np.empty(
        (
            len(pooled),
            2
        ),
        dtype=np.float64
    )

    circuit = build_survival_circuit(
        phase
    )

    for start in range(
        0,
        len(pooled),
        QUANTUM_BATCH
    ):

        end = min(
            start + QUANTUM_BATCH,
            len(pooled)
        )

        count = end - start

        amplitudes = prepare_survival_amplitudes(
            risk[start:end],
            events[start:end],
            pooled[start:end],
            pooling
        )

        initial = Statevector(
            amplitudes.ravel()
        )

        evolved = initial.evolve(
            circuit,
            qargs=[0, 1, 2]
        )

        state = np.asarray(
            evolved.data,
            dtype=np.complex128
        ).reshape(
            amplitudes.shape
        )

        accepted = state[
            :count,
            :,
            0,
            :
        ]

        probabilities = (
            np.abs(accepted) ** 2
        )

        total = probabilities.sum(
            axis=2
        )

        if np.any(total <= 0.0):

            raise ArithmeticError(
                "Nulta masa Quantum postselekcije."
            )

        output[start:end] = (
            probabilities[:, :, 1]
            /
            total
        )

    if not np.all(np.isfinite(output)):

        raise ArithmeticError(
            "Neispravna Quantum procena hazarda."
        )

    if np.any(
        (output <= 0.0)
        |
        (output >= 1.0)
    ):

        raise ArithmeticError(
            "Quantum hazard je izvan otvorenog intervala (0,1)."
        )

    individual = output[
        :,
        0
    ].reshape(shape)

    conditional = output[
        :,
        1
    ].reshape(shape)

    return individual, conditional


# ============================================================
# 10. ZAJEDNICKA RASPODELA SEDMORKI
#
# Dva procesa imaju sopstvene uslovne hazarde:
#
# h0_j = individualni Quantum Kaplan-Meier
# h1_j = uslovni Quantum Kaplan-Meier
#
# Za svaki proces:
#
# odds_j = h_j / (1-h_j)
#
# P_r(S | |S|=7) =
#
# proizvod_j u S odds_rj / e7(odds_r)
#
# Zajednicka raspodela:
#
# P(S) = pi P_0(S) + (1-pi) P_1(S)
#
# pi se bira hronoloskom validacijom.
#
# Zajednicki latentni proces povezuje sve brojeve
# konkretne sedmorke.
# ============================================================

def hazard_to_odds(hazards):

    hazards = np.asarray(
        hazards,
        dtype=np.float64
    )

    if np.any(
        (hazards <= 0.0)
        |
        (hazards >= 1.0)
    ):

        raise ValueError(
            "Hazard mora biti izmedju 0 i 1."
        )

    return (
        hazards
        /
        (1.0 - hazards)
    )


# ============================================================
# 11. ELEMENTARNI SIMETRICNI POLINOMI
#
# e_k predstavlja sumu proizvoda svih k-podskupova.
#
# Koristi se za egzaktnu normalizaciju
# raspodele fiksne kardinalnosti.
# ============================================================

def elementary_symmetric(
    values,
    degree=K
):

    values = np.asarray(
        values,
        dtype=np.float64
    )

    width = values.shape[-1]

    if not 0 <= degree <= width:

        raise ValueError(
            "Neispravan stepen polinoma."
        )

    coefficients = np.zeros(
        values.shape[:-1] + (degree + 1,),
        dtype=np.float64
    )

    coefficients[..., 0] = 1.0

    for position in range(width):

        upper = min(
            degree,
            position + 1
        )

        for order in range(
            upper,
            0,
            -1
        ):

            coefficients[..., order] += (
                values[..., position]
                *
                coefficients[..., order - 1]
            )

    result = coefficients[..., degree]

    if not np.all(np.isfinite(result)):

        raise ArithmeticError(
            "Neispravna particiona funkcija."
        )

    return result


# ============================================================
# 12. VEROVATNOCE STVARNIH KOMBINACIJA
# ============================================================

def component_log_probabilities(
    hazards,
    actual_indices
):

    odds = hazard_to_odds(
        hazards
    )

    partition = elementary_symmetric(
        odds,
        K
    )

    if np.any(partition <= 0.0):

        raise ArithmeticError(
            "Nulta particiona funkcija."
        )

    chosen = np.take_along_axis(
        odds,
        actual_indices,
        axis=1
    )

    log_probability = (
        np.log(chosen).sum(axis=1)
        -
        np.log(partition)
    )

    if not np.all(
        np.isfinite(log_probability)
    ):

        raise ArithmeticError(
            "Neispravna log-verovatnoca."
        )

    if np.any(log_probability > TOL):

        raise ArithmeticError(
            "Verovatnoca sedmorke je veca od 1."
        )

    return log_probability


def mixture_log_probabilities(
    individual_log,
    conditional_log,
    regime_weight
):

    if not 0.0 < regime_weight < 1.0:

        raise ValueError(
            "Neispravna tezina procesa."
        )

    return np.logaddexp(
        math.log(regime_weight)
        +
        individual_log,
        math.log1p(-regime_weight)
        +
        conditional_log
    )


def mixture_nll(
    individual_log,
    conditional_log,
    regime_weight
):

    log_probability = mixture_log_probabilities(
        individual_log,
        conditional_log,
        regime_weight
    )

    return float(
        -np.mean(log_probability)
    )


# ============================================================
# 13. HRONOLOSKA VALIDACIJA
#
# Bira se:
#
# - jacina objedinjavanja lokalnih i zajednickih krivih
# - relativna kvantna faza
# - relativna tezina dva procesa cekanja
#
# Svaka istorijska procena koristi samo informacije
# dostupne pre odgovarajuceg ciljnog kola.
# ============================================================

def select_parameters(
    validation_features,
    validation_draws
):

    actual_indices = (
        validation_draws.astype(
            np.int64
        )
        -
        1
    )

    best_parameters = None
    best_loss = math.inf

    for pooling in POOLING_GRID:

        for phase in PHASE_GRID:

            individual, conditional = (
                quantum_survival_hazards(
                    validation_features,
                    pooling,
                    phase
                )
            )

            individual_log = (
                component_log_probabilities(
                    individual,
                    actual_indices
                )
            )

            conditional_log = (
                component_log_probabilities(
                    conditional,
                    actual_indices
                )
            )

            for regime_weight in REGIME_GRID:

                loss = mixture_nll(
                    individual_log,
                    conditional_log,
                    regime_weight
                )

                if DETAILS:

                    print(
                        f"Pooling {pooling:.1f} | "
                        f"Faza {phase:.5f} | "
                        f"Proces {regime_weight:.2f} | "
                        f"NLL {loss:.8f}"
                    )

                if loss < best_loss:

                    best_loss = loss

                    best_parameters = Parameters(
                        pooling=float(pooling),
                        phase=float(phase),
                        regime_weight=float(
                            regime_weight
                        )
                    )

    if best_parameters is None:

        raise ArithmeticError(
            "Validacija nije pronasla parametre."
        )

    return best_parameters, best_loss


# ============================================================
# 14. NEZAVISNI HRONOLOSKI TEST
#
# Hiperparametri ostaju fiksirani tokom testa.
#
# Istorija se prosiruje tek nakon svakog
# stvarno poznatog rezultata.
# ============================================================

def evaluate_test(
    test_features,
    test_draws,
    parameters
):

    actual_indices = (
        test_draws.astype(
            np.int64
        )
        -
        1
    )

    individual, conditional = (
        quantum_survival_hazards(
            test_features,
            parameters.pooling,
            parameters.phase
        )
    )

    individual_log = component_log_probabilities(
        individual,
        actual_indices
    )

    conditional_log = component_log_probabilities(
        conditional,
        actual_indices
    )

    return mixture_nll(
        individual_log,
        conditional_log,
        parameters.regime_weight
    )


# ============================================================
# 15. GEOMETRIJSKI MAP DEKODER
#
# Svaki kandidat predstavlja tacku:
#
# x(S) = suma_j log(odds_0j)
# y(S) = suma_j log(odds_1j)
#
# Maksimizuje se:
#
# log(
#     exp(x + c0)
#     +
#     exp(y + c1)
# )
#
# Funkcija je konveksna i rastuca po obe koordinate.
#
# Dovoljno je zadrzati temena gornjeg konveksnog
# omotaca nedominiranih tacaka.
#
# Stanje sadrzi:
#
# - broj izabranih elemenata
# - duzinu trenutnog uzastopnog niza
# - dve logaritamske komponente
# - binarnu masku kombinacije
# ============================================================

def upper_convex_hull(points):

    if len(points) <= 1:

        return points

    # Prvo sortiranje po x.
    # Za isti x prednost ima veci y.

    ordered = sorted(
        points,
        key=lambda item: (
            item[0],
            -item[1],
            item[2]
        )
    )

    unique = []

    previous_x = None

    for point in ordered:

        x, y, mask = point

        if (
            previous_x is not None
            and x == previous_x
        ):

            continue

        unique.append(
            (x, y, mask)
        )

        previous_x = x

    # Uklanjanje dominiranih tacaka.
    #
    # Ako druga tacka ima i veci x i veci y,
    # prva tacka ne moze biti optimalna.

    nondominated = []

    best_y = -math.inf

    for point in reversed(unique):

        if point[1] > best_y:

            nondominated.append(
                point
            )

            best_y = point[1]

    nondominated.reverse()

    if len(nondominated) <= 2:

        return nondominated

    hull = []

    for point in nondominated:

        while len(hull) >= 2:

            first = hull[-2]
            second = hull[-1]

            cross = (
                (second[0] - first[0])
                *
                (point[1] - first[1])
                -
                (second[1] - first[1])
                *
                (point[0] - first[0])
            )

            # Pozitivan proizvod oznacava da je
            # srednja tacka ispod gornjeg omotaca.

            if cross > 1.0e-14:

                hull.pop()

            else:

                break

        hull.append(point)

    return hull


# ============================================================
# 16. EGZAKTNA PROPAGACIJA KONVEKSNIH OMOTACA
#
# Za svaki broj postoje dve odluke:
#
# - broj nije izabran
# - broj je izabran
#
# U svakom stanju cuvaju se samo geometrijski
# relevantni kandidati.
#
# Ogranicenje od cetiri uzastopna broja je
# sastavni deo dozvoljenog prostora pretrage.
# ============================================================

def exact_survival_map(
    individual,
    conditional,
    regime_weight,
    selected=K,
    max_run=MAX_RUN
):

    individual = np.asarray(
        individual,
        dtype=np.float64
    )

    conditional = np.asarray(
        conditional,
        dtype=np.float64
    )

    if individual.shape != conditional.shape:

        raise ValueError(
            "Neuskladjene komponente raspodele."
        )

    width = len(individual)

    if not 0 <= selected <= width:

        raise ValueError(
            "Neispravna kardinalnost."
        )

    if max_run < 1:

        raise ValueError(
            "Neispravna granica uzastopnih brojeva."
        )

    if not 0.0 < regime_weight < 1.0:

        raise ValueError(
            "Neispravna tezina procesa."
        )

    odds_first = hazard_to_odds(
        individual
    )

    odds_second = hazard_to_odds(
        conditional
    )

    log_first = np.log(
        odds_first
    )

    log_second = np.log(
        odds_second
    )

    partition_first = float(
        elementary_symmetric(
            odds_first,
            selected
        )
    )

    partition_second = float(
        elementary_symmetric(
            odds_second,
            selected
        )
    )

    if (
        partition_first <= 0.0
        or partition_second <= 0.0
    ):

        raise ArithmeticError(
            "Neispravna normalizacija komponenti."
        )

    constant_first = (
        math.log(regime_weight)
        -
        math.log(partition_first)
    )

    constant_second = (
        math.log1p(-regime_weight)
        -
        math.log(partition_second)
    )

    # Pocetno stanje:
    #
    # nijedan broj nije izabran.

    states = {
        (0, 0): [
            (0.0, 0.0, 0)
        ]
    }

    maximum_hull_size = 1

    for position in range(width):

        remaining = (
            width - position - 1
        )

        next_states = {}

        addition_first = float(
            log_first[position]
        )

        addition_second = float(
            log_second[position]
        )

        bit = (
            1 << position
        )

        for key, points in states.items():

            count, run = key

            # ------------------------------------------------
            # Odluka 0.
            # ------------------------------------------------

            if count + remaining >= selected:

                next_states.setdefault(
                    (count, 0),
                    []
                ).extend(points)

            # ------------------------------------------------
            # Odluka 1.
            # ------------------------------------------------

            if (
                count < selected
                and run < max_run
                and count + 1 + remaining >= selected
            ):

                destination = next_states.setdefault(
                    (count + 1, run + 1),
                    []
                )

                for first, second, mask in points:

                    destination.append(
                        (
                            first + addition_first,
                            second + addition_second,
                            mask | bit
                        )
                    )

        states = {}

        for key, points in next_states.items():

            hull = upper_convex_hull(
                points
            )

            states[key] = hull

            maximum_hull_size = max(
                maximum_hull_size,
                len(hull)
            )

        if not states:

            raise ArithmeticError(
                "Ne postoji dozvoljen nastavak MAP pretrage."
            )

    best_score = -math.inf
    best_mask = None

    for key, points in states.items():

        count, run = key

        if count != selected:
            continue

        for first, second, mask in points:

            score = float(
                np.logaddexp(
                    first + constant_first,
                    second + constant_second
                )
            )

            if (
                score > best_score
                or (
                    score == best_score
                    and (
                        best_mask is None
                        or mask < best_mask
                    )
                )
            ):

                best_score = score
                best_mask = mask

    if best_mask is None:

        raise ArithmeticError(
            "MAP maksimum nije pronadjen."
        )

    if best_mask.bit_count() != selected:

        raise ArithmeticError(
            "MAP ima pogresnu kardinalnost."
        )

    if not math.isfinite(best_score):

        raise ArithmeticError(
            "Neispravna MAP log-verovatnoca."
        )

    return (
        best_mask,
        best_score,
        maximum_hull_size
    )


# ============================================================
# 17. POMOCNE FUNKCIJE
# ============================================================

def mask_to_numbers(mask):

    numbers = []

    while mask:

        lowest = mask & -mask

        numbers.append(
            lowest.bit_length()
        )

        mask ^= lowest

    return tuple(numbers)


def longest_run(numbers):

    numbers = tuple(
        sorted(int(value) for value in numbers)
    )

    if not numbers:
        return 0

    current = 1
    longest = 1

    for first, second in zip(
        numbers,
        numbers[1:]
    ):

        if second == first + 1:

            current += 1

        else:

            current = 1

        longest = max(
            longest,
            current
        )

    return longest


def validate_prediction(numbers):

    if len(numbers) != K:

        raise ArithmeticError(
            "NEXT nema sedam brojeva."
        )

    if len(set(numbers)) != K:

        raise ArithmeticError(
            "NEXT sadrzi ponovljene brojeve."
        )

    if min(numbers) < 1 or max(numbers) > N:

        raise ArithmeticError(
            "NEXT je izvan opsega 1-39."
        )

    if longest_run(numbers) > MAX_RUN:

        raise ArithmeticError(
            "NEXT sadrzi vise od cetiri uzastopna broja."
        )


# ============================================================
# 18. MARGINALNE VEROVATNOCE KOMPONENTE
#
# P(j ukljucen | tacno K brojeva) =
#
# odds_j * e_(K-1)(odds bez j) / e_K(odds)
#
# Koristi se za proveru normalizacije.
# Ne koristi se za izbor sedam najbolje rangiranih brojeva.
# ============================================================

def component_marginals(
    hazards,
    selected=K
):

    odds = hazard_to_odds(
        hazards
    )

    partition = float(
        elementary_symmetric(
            odds,
            selected
        )
    )

    if partition <= 0.0:

        raise ArithmeticError(
            "Neispravna marginalna normalizacija."
        )

    output = np.zeros(
        len(odds),
        dtype=np.float64
    )

    if selected == 0:

        return output

    for number in range(len(odds)):

        remaining = np.delete(
            odds,
            number
        )

        coefficient = float(
            elementary_symmetric(
                remaining,
                selected - 1
            )
        )

        output[number] = (
            odds[number]
            *
            coefficient
            /
            partition
        )

    if not np.isclose(
        output.sum(),
        selected,
        atol=1.0e-8,
        rtol=0.0
    ):

        raise ArithmeticError(
            "Zbir marginalnih verovatnoca nije ispravan."
        )

    if (
        np.min(output) < -TOL
        or np.max(output) > 1.0 + TOL
    ):

        raise ArithmeticError(
            "Marginalna verovatnoca izvan granica."
        )

    return output


# ============================================================
# 19. PROVERA KAPLAN-MEIER ESTIMATORA
#
# Poznati zavrseni intervali:
#
# 1, 2, 2, 4
#
# Jedan desno cenzurisan interval:
#
# 3
#
# Rizici:
#
# R(1)=5
# R(2)=4
# R(3)=2
# R(4)=1
#
# Dogadjaji:
#
# D(1)=1
# D(2)=2
# D(3)=0
# D(4)=1
# ============================================================

def verify_kaplan_meier():

    risk = np.asarray(
        [5, 4, 2, 1],
        dtype=np.float64
    )

    events = np.asarray(
        [1, 2, 0, 1],
        dtype=np.float64
    )

    survival, hazard = kaplan_meier_curve(
        risk,
        events
    )

    expected_hazard = np.asarray(
        [0.2, 0.5, 0.0, 1.0]
    )

    expected_survival = np.asarray(
        [0.8, 0.4, 0.4, 0.0]
    )

    if not np.allclose(
        hazard,
        expected_hazard,
        atol=TOL,
        rtol=0.0
    ):

        raise ArithmeticError(
            "Kaplan-Meier hazard nije ispravan."
        )

    if not np.allclose(
        survival,
        expected_survival,
        atol=TOL,
        rtol=0.0
    ):

        raise ArithmeticError(
            "Kaplan-Meier prezivljavanje nije ispravno."
        )


# ============================================================
# 20. PROVERA DESNOG CENZURISANJA
#
# Broj 1 se pojavljuje u kolima:
#
# 0, 2, 5
#
# Poslednja dva poznata kola su bez broja 1.
#
# Zavrseni intervali: 2 i 3
# Cenzurisani interval: 2
#
# Sledeci upit odnosi se na starost 3.
# ============================================================

def verify_censoring():

    history = KaplanMeierHistory(
        maximum_time=20
    )

    appearances = {
        0,
        2,
        5
    }

    for time in range(8):

        draw = np.zeros(
            N,
            dtype=np.int8
        )

        if time in appearances:

            draw[
                [0, 1, 2, 3, 4, 5, 6]
            ] = 1

        else:

            draw[
                [1, 2, 3, 4, 5, 6, 7]
            ] = 1

        history.update(draw)

    expected_risk = np.asarray(
        [3, 3, 1],
        dtype=np.int64
    )

    expected_events = np.asarray(
        [0, 1, 1],
        dtype=np.int64
    )

    if not np.array_equal(
        history.individual_risk[
            0,
            1:4
        ],
        expected_risk
    ):

        raise ArithmeticError(
            "Desno cenzurisanje rizika nije ispravno."
        )

    if not np.array_equal(
        history.individual_events[
            0,
            1:4
        ],
        expected_events
    ):

        raise ArithmeticError(
            "Desno cenzurisanje dogadjaja nije ispravno."
        )

    features = history.features()

    if features.waiting_age[0] != 2:

        raise ArithmeticError(
            "Neispravno trajanje nezavrsenog intervala."
        )

    if features.previous_interval[0] != 3:

        raise ArithmeticError(
            "Neispravan prethodni interval."
        )

    if features.individual_risk[0] != 1:

        raise ArithmeticError(
            "Buduca izlozenost je prerano ukljucena."
        )


# ============================================================
# 21. NEZAVISNA PROVERA QISKIT INTERFERENCIJE
#
# Za lokalni rizik R, dogadjaje D i pooled hazard h:
#
# A_event =
#
# sqrt(D) + exp(i*phi) sqrt(lambda*h)
#
# A_wait =
#
# sqrt(R-D) + exp(i*phi) sqrt(lambda*(1-h))
#
# P_event =
#
# |A_event|^2 / (|A_event|^2 + |A_wait|^2)
#
# Analiticki izraz koristi se samo za kontrolu.
# ============================================================

def verify_quantum_interference():

    features = SurvivalFeatures(
        individual_risk=np.asarray(
            [[0.0, 12.0, 35.0, 54.0]]
        ),
        individual_events=np.asarray(
            [[0.0, 3.0, 7.0, 0.0]]
        ),
        conditional_risk=np.asarray(
            [[5.0, 18.0, 0.0, 42.0]]
        ),
        conditional_events=np.asarray(
            [[2.0, 5.0, 0.0, 42.0]]
        ),
        pooled_hazard=np.asarray(
            [[0.18, 0.21, 0.16, 0.23]]
        ),
        waiting_age=np.asarray(
            [[0, 3, 8, 15]]
        ),
        previous_interval=np.asarray(
            [[2, 6, 4, 9]]
        )
    )

    pooling = 16.0

    for phase in PHASE_GRID:

        individual, conditional = (
            quantum_survival_hazards(
                features,
                pooling,
                phase
            )
        )

        for risk, events, measured in (
            (
                features.individual_risk,
                features.individual_events,
                individual
            ),
            (
                features.conditional_risk,
                features.conditional_events,
                conditional
            )
        ):

            pooled = features.pooled_hazard

            phase_factor = np.exp(
                1j * phase
            )

            event_amplitude = (
                np.sqrt(events)
                +
                phase_factor
                *
                np.sqrt(
                    pooling * pooled
                )
            )

            waiting_amplitude = (
                np.sqrt(risk - events)
                +
                phase_factor
                *
                np.sqrt(
                    pooling * (1.0 - pooled)
                )
            )

            event_mass = (
                np.abs(event_amplitude) ** 2
            )

            waiting_mass = (
                np.abs(waiting_amplitude) ** 2
            )

            expected = (
                event_mass
                /
                (event_mass + waiting_mass)
            )

            if not np.allclose(
                measured,
                expected,
                atol=TOL,
                rtol=0.0
            ):

                raise ArithmeticError(
                    "Qiskit procena hazarda nije ispravna."
                )


# ============================================================
# 22. EGZAKTNA PROVERA KONVEKSNOG DEKODERA
#
# Mali deterministicki prostor od 12 brojeva.
#
# Iscrpno se izracunavaju sve sedmorke.
#
# Proverava se:
#
# - normalizacija obe komponente
# - normalizacija njihove mesavine
# - zajednicki MAP maksimum
# - ogranicenje uzastopnih brojeva
# ============================================================

def verify_convex_decoder():

    width = 12

    positions = np.arange(
        width,
        dtype=np.float64
    )

    individual = (
        0.24
        +
        0.11
        *
        np.sin(
            positions * 0.73 + 0.21
        )
    )

    conditional = (
        0.29
        +
        0.14
        *
        np.cos(
            positions * 0.91 + 0.37
        )
    )

    odds_first = hazard_to_odds(
        individual
    )

    odds_second = hazard_to_odds(
        conditional
    )

    first_partition = float(
        elementary_symmetric(
            odds_first,
            K
        )
    )

    second_partition = float(
        elementary_symmetric(
            odds_second,
            K
        )
    )

    candidates = []

    first_total = 0.0
    second_total = 0.0

    for indices in combinations(
        range(width),
        K
    ):

        first_probability = (
            math.prod(
                float(odds_first[index])
                for index in indices
            )
            /
            first_partition
        )

        second_probability = (
            math.prod(
                float(odds_second[index])
                for index in indices
            )
            /
            second_partition
        )

        first_total += first_probability
        second_total += second_probability

        mask = sum(
            1 << index
            for index in indices
        )

        run = longest_run(
            indices
        )

        candidates.append(
            (
                mask,
                run,
                first_probability,
                second_probability
            )
        )

    if not math.isclose(
        first_total,
        1.0,
        abs_tol=TOL,
        rel_tol=0.0
    ):

        raise ArithmeticError(
            "Prva raspodela nije normalizovana."
        )

    if not math.isclose(
        second_total,
        1.0,
        abs_tol=TOL,
        rel_tol=0.0
    ):

        raise ArithmeticError(
            "Druga raspodela nije normalizovana."
        )

    for weight in (
        0.15,
        0.50,
        0.85
    ):

        for max_run in (
            2,
            3,
            4,
            7
        ):

            exhaustive = {}

            for mask, run, first, second in candidates:

                if run > max_run:
                    continue

                exhaustive[mask] = (
                    weight * first
                    +
                    (1.0 - weight) * second
                )

            if not exhaustive:
                continue

            expected = max(
                exhaustive.values()
            )

            mask, score, _ = exact_survival_map(
                individual,
                conditional,
                weight,
                selected=K,
                max_run=max_run
            )

            if mask not in exhaustive:

                raise ArithmeticError(
                    "Konveksni dekoder je vratio nedozvoljenu kombinaciju."
                )

            if not math.isclose(
                math.exp(score),
                expected,
                abs_tol=1.0e-12,
                rel_tol=1.0e-10
            ):

                raise ArithmeticError(
                    "Konveksni MAP maksimum nije ispravan."
                )

            if not math.isclose(
                exhaustive[mask],
                expected,
                abs_tol=1.0e-12,
                rel_tol=1.0e-10
            ):

                raise ArithmeticError(
                    "Rekonstrukcija MAP maksimuma nije ispravna."
                )

    # Poseban granicni slucaj:
    # obe komponente su identicne.

    mask, score, _ = exact_survival_map(
        individual,
        individual,
        regime_weight=0.5,
        selected=K,
        max_run=7
    )

    selected_indices = np.argsort(
        -odds_first,
        kind="stable"
    )[:K]

    expected = (
        np.prod(
            odds_first[selected_indices]
        )
        /
        first_partition
    )

    if not math.isclose(
        math.exp(score),
        float(expected),
        abs_tol=1.0e-12,
        rel_tol=1.0e-10
    ):

        raise ArithmeticError(
            "Granicni slucaj identicnih procesa nije ispravan."
        )


# ============================================================
# 23. ZAVRSNI NEXT
#
# Poslednja procena koristi sve zavrsene intervale
# i stvarno posmatrane delove nezavrsenih intervala.
#
# Nema izmisljanja buducih vremena pojavljivanja.
# ============================================================

def final_next(
    next_features,
    parameters
):

    individual_batch, conditional_batch = (
        quantum_survival_hazards(
            next_features,
            parameters.pooling,
            parameters.phase
        )
    )

    individual = individual_batch[0]

    conditional = conditional_batch[0]

    (
        mask,
        log_probability,
        maximum_hull_size
    ) = exact_survival_map(
        individual,
        conditional,
        parameters.regime_weight,
        selected=K,
        max_run=MAX_RUN
    )

    prediction = mask_to_numbers(
        mask
    )

    validate_prediction(
        prediction
    )

    indices = (
        np.asarray(
            prediction,
            dtype=np.int64
        )
        -
        1
    )

    # Nezavisna rekonstrukcija verovatnoce sedmorke.

    first_log = component_log_probabilities(
        individual[None, :],
        indices[None, :]
    )

    second_log = component_log_probabilities(
        conditional[None, :],
        indices[None, :]
    )

    reconstructed = float(
        mixture_log_probabilities(
            first_log,
            second_log,
            parameters.regime_weight
        )[0]
    )

    if not math.isclose(
        reconstructed,
        log_probability,
        abs_tol=TOL,
        rel_tol=0.0
    ):

        raise ArithmeticError(
            "NEXT verovatnoca nije ispravno rekonstruisana."
        )

    # Nezavisna provera marginalnih raspodela.

    marginal_first = component_marginals(
        individual
    )

    marginal_second = component_marginals(
        conditional
    )

    marginal = (
        parameters.regime_weight * marginal_first
        +
        (
            1.0 - parameters.regime_weight
        )
        *
        marginal_second
    )

    if not np.isclose(
        marginal.sum(),
        K,
        atol=1.0e-8,
        rtol=0.0
    ):

        raise ArithmeticError(
            "Zajednicka marginalna raspodela nije ispravna."
        )

    if log_probability > TOL:

        raise ArithmeticError(
            "NEXT verovatnoca prelazi 1."
        )

    if DETAILS:

        print()
        print("Kaplan-Meier NEXT dijagnostika")

        print(
            f"Pooling: "
            f"{parameters.pooling:.4f}"
        )

        print(
            f"Kvantna faza: "
            f"{parameters.phase:.8f}"
        )

        print(
            f"Individualni proces: "
            f"{parameters.regime_weight:.4f}"
        )

        print(
            f"Uslovni proces: "
            f"{1.0 - parameters.regime_weight:.4f}"
        )

        print(
            f"Najveci konveksni omotac: "
            f"{maximum_hull_size}"
        )

        for number in prediction:

            index = number - 1

            age = int(
                next_features.waiting_age[
                    0,
                    index
                ]
            )

            previous = int(
                next_features.previous_interval[
                    0,
                    index
                ]
            )

            risk = int(
                next_features.individual_risk[
                    0,
                    index
                ]
            )

            events = int(
                next_features.individual_events[
                    0,
                    index
                ]
            )

            print(
                f"Broj {number:02d} | "
                f"Cekanje {age:3d} | "
                f"Prethodni interval {previous:3d} | "
                f"R {risk:4d} | "
                f"D {events:4d} | "
                f"H1 {individual[index]:.6f} | "
                f"H2 {conditional[index]:.6f}"
            )

        print(
            f"NEXT log P: "
            f"{log_probability:.10f}"
        )

        print(
            f"NEXT P: "
            f"{math.exp(log_probability):.12e}"
        )

        print(
            f"Najduzi uzastopni niz: "
            f"{longest_run(prediction)}"
        )

    return (
        prediction,
        log_probability,
        individual,
        conditional
    )


# ============================================================
# 24. OBRADA JEDNOG CSV-a
# ============================================================

def process_file(path):

    draws = load_csv(
        path
    )

    states = encode_draws(
        draws
    )

    train_end, validation_end = (
        chronological_split(
            len(states)
        )
    )

    features = collect_survival_features(
        states,
        train_end
    )

    validation_count = (
        validation_end - train_end
    )

    test_count = (
        len(states) - validation_end
    )

    validation_features = slice_features(
        features,
        0,
        validation_count
    )

    test_features = slice_features(
        features,
        validation_count,
        validation_count + test_count
    )

    next_features = slice_features(
        features,
        validation_count + test_count,
        validation_count + test_count + 1
    )

    if len(
        next_features.pooled_hazard
    ) != 1:

        raise ArithmeticError(
            "Neispravno izdvajanje NEXT karakteristika."
        )

    parameters, validation_nll = (
        select_parameters(
            validation_features,
            draws[
                train_end:
                validation_end
            ]
        )
    )

    test_nll = evaluate_test(
        test_features,
        draws[validation_end:],
        parameters
    )

    (
        prediction,
        log_probability,
        individual,
        conditional
    ) = final_next(
        next_features,
        parameters
    )

    if DETAILS:

        print()
        print(f"CSV: {path.name}")

        print(
            f"Ukupno kola: {len(states)}"
        )

        print(
            f"Pocetni trening: {train_end}"
        )

        print(
            f"Validacija: {validation_count}"
        )

        print(
            f"Test: {test_count}"
        )

    return Result(
        filename=path.name,
        parameters=parameters,
        validation_nll=validation_nll,
        test_nll=test_nll,
        prediction=prediction,
        log_probability=log_probability,
        individual=individual,
        conditional=conditional,
        waiting_age=(
            next_features.waiting_age[0].copy()
        )
    )


# ============================================================
# 25. PROVERA ISTIH NEXT KOMBINACIJA
#
# Porede se:
#
# - trenutna vremena cekanja
# - individualne Quantum procene
# - uslovne Quantum procene
# - nauceni hiperparametri
#
# Rezultati se ne menjaju vestacki.
# ============================================================

def check_duplicate_predictions(results):

    for first, second in combinations(
        results,
        2
    ):

        if first.prediction != second.prediction:
            continue

        first_difference = float(
            np.max(
                np.abs(
                    first.individual
                    -
                    second.individual
                )
            )
        )

        second_difference = float(
            np.max(
                np.abs(
                    first.conditional
                    -
                    second.conditional
                )
            )
        )

        same_waiting = np.array_equal(
            first.waiting_age,
            second.waiting_age
        )

        same_parameters = (
            first.parameters
            ==
            second.parameters
        )

        print()
        print("PROVERA ISTOG NEXT REZULTATA")
        print(first.filename)
        print(second.filename)

        if (
            first_difference <= TOL
            and second_difference <= TOL
            and same_waiting
            and same_parameters
        ):

            print(
                "Upozorenje: gotovo identicni Kaplan-Meier modeli."
            )

        else:

            print(
                "Razlicite krive cekanja imaju isti MAP maksimum."
            )

        if DETAILS:

            print(
                f"Razlika individualnih procena: "
                f"{first_difference:.12e}"
            )

            print(
                f"Razlika uslovnih procena: "
                f"{second_difference:.12e}"
            )

            print(
                f"Identicna vremena cekanja: "
                f"{same_waiting}"
            )


# ============================================================
# 26. KRATAK ISPIS
# ============================================================

def print_result(result):

    formatted = " ".join(
        f"{number:02d}"
        for number in result.prediction
    )

    print()
    print(result.filename)

    print(
        f"VALIDACIJA | NLL "
        f"{result.validation_nll:.8f}"
    )

    print(
        f"TEST       | NLL "
        f"{result.test_nll:.8f}"
    )

    print(
        f"NEXT       | {formatted}"
    )


# ============================================================
# 27. MAIN
# ============================================================

def main():

    print("=" * 68)
    print("Quantum Kaplan-Meier V1")
    print("Right-Censored Survival | Conditional Recurrence")
    print("Qiskit Survival Interference | Convex Hull MAP")
    print("=" * 68)

    verify_kaplan_meier()

    verify_censoring()

    verify_quantum_interference()

    verify_convex_decoder()

    if DETAILS:

        print("Kaplan-Meier estimator: OK")
        print("Desno cenzurisanje: OK")
        print("Qiskit interferencija: OK")
        print("Normalizacija raspodele: OK")
        print("Konveksni MAP maksimum: OK")

    results = []

    for path in FILES:

        result = process_file(
            path
        )

        results.append(
            result
        )

        print_result(
            result
        )

    check_duplicate_predictions(
        results
    )

    print()
    print("=" * 68)


if __name__ == "__main__":

    main()



"""
====================================================================
Quantum Kaplan-Meier V1
Right-Censored Survival | Conditional Recurrence
Qiskit Survival Interference | Convex Hull MAP
====================================================================

loto7_4736_k99.csv
VALIDACIJA | NLL 16.55403921
TEST       | NLL 16.55505192
NEXT       | 05 06 08 14 17 22 32

loto7_4736_k99_loto_2990.csv
VALIDACIJA | NLL 16.55477525
TEST       | NLL 16.56003208
NEXT       | 03 06 08 15 16 22 34

loto7_4736_k99_loto_plus_1746.csv
VALIDACIJA | NLL 16.55743601
TEST       | NLL 16.55936587
NEXT       | 03 09 18 20 23 31 34

====================================================================
"""



"""
Učenje raspodele vremena do ponovnog pojavljivanja broja.
- Učim istorijske intervale između pojavljivanja svakog broja.
- Uključujem nezavršene intervale čekanja kao desno cenzurisane podatke.
- Procenjujem uslovnu verovatnoću pojavljivanja u narednom kolu na osnovu dosadašnjeg čekanja.
- Qiskit amplitudama modeluje prelaz između stanja čekanja i pojavljivanja.
Posebnost metode je što duže odsustvo broja ne podrazumeva automatski veću verovatnoću pojavljivanja. Tu zavisnost učim iz podataka.

Kaplan-Meier metodologija — NIST

Kako da nezavršeni intervali čekanja uđu u procenu bez korišćenja budućih kola. 


V1 koristi analizu vremena čekanja, desno cenzurisane intervale i kvantnu interferenciju između individualne i zajedničke krive preživljavanja.

Model ima dve specijalizovane procene.
- Individualni Kaplan-Meier — vreme do ponovnog pojavljivanja svakog broja.
- Uslovni Kaplan-Meier — zavisnost narednog vremena čekanja od prethodnog završenog intervala.
Qiskit formira prediktivne verovatnoće oba procesa. Završni dekoder koristi geometriju konveksnog omotača za pronalaženje maksimuma zajedničke raspodele sedmorki.


Quantum deo — Qiskit koherentno kombinuje amplitude nastavka čekanja i pojavljivanja. Dobijene verovatnoće neposredno učestvuju u validaciji, testu i NEXT predikciji.

Klasični deo — evidencija vremena čekanja, Kaplan-Meierovi skupovi rizika, izbor parametara i geometrijski MAP dekoder.

Posebno sam proverio matematičku logiku desnog cenzurisanja. Ako je broj izostao pet kola, naredna predikcija koristi šesti interval čekanja bez unapred uračunatog šestog ishoda.

Ugrađene su provere cenzurisanja, kvantne interferencije, normalizacije i maksimuma na smanjenom kombinatornom prostoru. 
"""
