"""From-scratch Differential Evolution over ordered quantization formats."""

from dataclasses import dataclass
from random import Random

from .allocation_objective import allocation_costs

POPULATION = 32
GENERATIONS = 100
CROSSOVER = 0.70
MIN_MUTATION = 0.35
MAX_MUTATION = 0.85
FIXED_MUTATION = (MIN_MUTATION + MAX_MUTATION) / 2
ARMS = ("phasecert_de", "random_search", "fixed_mutation", "plain_repair")


@dataclass(frozen=True)
class Problem:
    units: tuple
    formats: tuple
    costs: tuple
    sizes: tuple
    fixed_bytes: int
    cap_bytes: int

    @classmethod
    def from_tables(cls, losses, sizes, formats, fixed_bytes, cap_bytes):
        formats = tuple(formats)
        if not losses or len(formats) < 2 or len(set(formats)) != len(formats) or sizes.keys() != losses.keys():
            raise ValueError("Allocation needs matching block tables and distinct ordered formats")
        options = set(formats)
        for unit in losses:
            if losses[unit].keys() != options or sizes[unit].keys() != options:
                raise ValueError(f"Incomplete or unexpected precision choices for {unit}")
        objective = allocation_costs(losses, formats)
        units = tuple(objective)
        encoded = tuple(tuple(sizes[unit][fmt] for fmt in formats) for unit in units)
        for row in encoded:
            if any(type(n) is not int or n <= 0 for n in row) or any(a >= b for a, b in zip(row, row[1:])):
                raise ValueError("Encoded size must strictly increase with format rank")
        if type(fixed_bytes) is not int or fixed_bytes < 0 or type(cap_bytes) is not int or cap_bytes <= 0:
            raise ValueError("Packed-byte overhead and cap must be valid integers")
        return cls(units, formats, tuple(tuple(row.values()) for row in objective.values()),
                   encoded, fixed_bytes, cap_bytes)

    def assignment(self, candidate):
        return {unit: self.formats[rank] for unit, rank in zip(self.units, candidate, strict=True)}

    def vector(self, assignment):
        if assignment.keys() != set(self.units):
            raise ValueError("Allocation does not cover exactly the expected blocks")
        return tuple(self.formats.index(assignment[unit]) for unit in self.units)

    def bytes(self, candidate):
        return self.fixed_bytes + sum(row[rank] for row, rank in zip(self.sizes, candidate, strict=True))

    def objective(self, candidate):
        return sum(row[rank] for row, rank in zip(self.costs, candidate, strict=True))


def repair(problem, candidate, excess_aware):
    """Fit the encoded cap by the least surrogate damage per useful byte freed."""
    size = problem.bytes(candidate)
    excess = size - problem.cap_bytes
    if excess <= 0:
        return candidate, size, 0, 0, False
    candidate = list(candidate)
    steps = comparisons = 0
    while excess > 0:
        choice = None
        best_num, best_den = 0, 1
        for i, current in enumerate(candidate):
            costs, sizes = problem.costs[i], problem.sizes[i]
            for lower in range(current):
                freed = sizes[current] - sizes[lower]
                num = costs[lower] - costs[current]
                den = min(freed, excess) if excess_aware else freed
                comparisons += 1
                if choice is None or num * best_den < best_num * den:
                    choice = i, lower, freed
                    best_num, best_den = num, den
        if choice is None:
            raise ValueError("No feasible allocation under the encoded byte cap")
        i, lower, freed = choice
        candidate[i] = lower
        size -= freed
        excess -= freed
        steps += 1
    return tuple(candidate), size, steps, comparisons, True


def optimize(problem, seed, *, arm="phasecert_de", population=POPULATION, generations=GENERATIONS):
    """Count one fitness evaluation per initial or trial vector after byte repair."""
    if type(seed) is not int or not 4 <= population or generations < 0 or arm not in ARMS:
        raise ValueError("Invalid stochastic allocation settings")
    dimensions, formats = len(problem.units), len(problem.formats)
    if problem.bytes((0,) * dimensions) > problem.cap_bytes:
        return None
    rng = Random(seed)
    random_search = arm == "random_search"
    excess_aware = arm != "plain_repair"
    evaluations = saturation = steps = comparisons = over_cap = 0

    def sample():
        return tuple(rng.randrange(formats) for _ in problem.units)

    def evaluate(vector):
        nonlocal evaluations, steps, comparisons, over_cap
        vector, size, moves, scores, exceeded = repair(problem, vector, excess_aware)
        evaluations += 1
        steps += moves
        comparisons += scores
        over_cap += exceeded
        return problem.objective(vector), vector, size

    members = [evaluate(sample()) for _ in range(population)]
    best = min(members)
    history = [best[0]]
    over_cap_fractions = [over_cap / population]
    mutation_scales = []
    for _ in range(generations):
        before = over_cap
        mutation = (FIXED_MUTATION if arm == "fixed_mutation" else
                    MIN_MUTATION + (MAX_MUTATION - MIN_MUTATION) * (1 - over_cap_fractions[-1]))
        if not random_search:
            mutation_scales.append(mutation)
        next_members = []
        for i, parent in enumerate(members):
            if random_search:
                trial = sample()
            else:
                parents = [members[j + (j >= i)][1] for j in rng.sample(range(population-1), 3)]
                forced = rng.randrange(dimensions)
                trial = list(parent[1])
                for j, (a, b, c) in enumerate(zip(*parents)):
                    if rng.random() < CROSSOVER or j == forced:
                        rank = round(a + mutation * (b-c))
                        saturation += rank < 0 or rank >= formats
                        trial[j] = min(formats-1, max(0, rank))
                trial = tuple(trial)
            child = evaluate(trial)
            next_members.append(min(parent, child))
        members = next_members
        best = min(members)
        history.append(best[0])
        over_cap_fractions.append((over_cap-before) / population)

    return {"seed": seed, "arm": arm, "allocation": problem.assignment(best[1]), "objective": best[0],
            "encoded_bytes": best[2], "fitness_evaluations": evaluations, "best_objective_history": history,
            "pre_repair_over_cap_fractions": over_cap_fractions, "mutation_scales": mutation_scales,
            "pre_repair_over_cap_candidates": over_cap, "clipped_coordinates": saturation,
            "repair_steps": steps, "repair_options_scored": comparisons}
