"""Integer TRAIN KL objective shared by both block-allocation engines."""


def allocation_costs(loss, formats):
    units = sorted(loss)
    scale = len(units)**2 * len(formats) + 1
    return {unit: {fmt: round(loss[unit][fmt] * 1_000_000) * scale + (index+1) * rank
                   for rank, fmt in enumerate(formats)} for index, unit in enumerate(units)}
