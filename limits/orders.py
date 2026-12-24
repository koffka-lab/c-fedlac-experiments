"""Reconstruct within-round shock request order, needed for the rolling quantile."""
from limits.history import arguments, histories, keyed, output, np
from head import check_frozen
import experiment as ex


class Record(ex.Actor):
    def choose(self, *args, **kwargs):
        ids, passes = super().choose(*args, **kwargs)
        Record.blocks.append(" ".join(map(str, ids)))
        return ids, passes


def main():
    args = arguments(__doc__)
    check_frozen()
    warnings = keyed("limits/warnings.csv")
    rows = []
    previous = None
    original = ex.Actor
    try:
        ex.Actor = Record
        for key, trace in histories():
            study, ds, seed, method = key
            if study != "shock" or key not in warnings:
                continue
            if previous != (ds, seed):
                world = ex.sample_world(ds, int(seed))
                previous = ds, seed
            Record.blocks = []
            _, tr = ex.run(world, study, method)
            np.testing.assert_array_equal(tr, np.column_stack([trace[c] for c in ex.COLUMNS]))
            before = int(warnings[key]["warning"])-1
            rows.append(dict(study=study, dataset=ds, seed=seed, method=method,
                             orders="|".join(Record.blocks[:before])))
    finally:
        ex.Actor = original
    check_frozen()
    assert len(rows) == 112
    output(args, "shock_order.csv", rows)
    print("Verified within-round request order from 112 re-executed shock trajectories.")


if __name__ == "__main__":
    main()
