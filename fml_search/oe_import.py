"""Shared-history initialization for a switch into OpenEvolve."""
from . import upstream as u


class ImportedHistoryDatabase(u.ProgramDatabase):
    """Keep one archive identity per imported candidate and one copy per island."""

    def __init__(self, **options):
        super().__init__(**options)
        self.imported_archive_owner = {}
        self.imported_island_copies = [{} for _ in range(self.num_islands)]
        self.imported_migration_progress = 0

    @property
    def migration_slot_interval(self):
        return self.num_islands * self.migration_interval

    def _archive_identity(self, program_id):
        return self.imported_archive_owner.get(program_id, program_id)

    def _archive_members_on_island(self, archive, island_id):
        copies = self.imported_island_copies[island_id]
        return [copies.get(pid, pid) for pid in archive
                if pid in copies or self.programs[pid].island == island_id]

    def _can_migrate_to(self, program, island_id):
        return (super()._can_migrate_to(program, island_id)
                and self._archive_identity(program.id) not in self.imported_island_copies[island_id])

    def advance_migration_clock(self):
        self.imported_migration_progress += 1
        if self.imported_migration_progress == self.migration_slot_interval:
            self.migrate_programs()
            self.imported_migration_progress = 0


def import_history(history, islands):
    db = ImportedHistoryDatabase(num_islands=islands, metric_direction=history.meta["direction"])
    lineage = {}
    imported = 0
    for row in history.rows:
        parents = lineage.get(row["parent_id"], [None] * islands)
        if row["score"] is None:
            # The original failed node and parent ID remain in the public checkpoint.
            lineage[row["id"]] = parents
            continue
        code = history.sources(row)
        step = row["step"]
        seed = step == 0
        complexity = u.compute_complexity(code)
        diversity = 0.5 if seed else u.compute_diversity(code, db._reference_programs)
        representative = f"import-{step:012d}-0000"
        local = []
        for island, parent in enumerate(parents):
            key = f"import-{step:012d}-{island:04d}"
            program = u.Program(id=key, code_snapshot=code, island=island, step_id=step,
                                parent_id=parent.id if parent else None,
                                generation=parent.generation + 1 if parent else 0,
                                action="seed" if seed else "evolve", primary_metric=row["score"],
                                is_buggy=False, analysis=row["provenance"].get("analysis", ""),
                                changes_description=row["description"], complexity=complexity,
                                diversity=diversity)
            db.imported_archive_owner[key] = representative
            db.imported_island_copies[island][representative] = key
            db.add(program, iteration=step)
            local.append(program)
        lineage[row["id"]] = local
        imported += int(not seed)
    db.imported_migration_progress = imported % db.migration_slot_interval

    # Preserve the existing multibranch failure hints for every initialized island.
    if history.meta["source"] == "multi_ar":
        failures = [f"Step {r['step']}: {r['description']} | {r['error']}"
                    for r in history.rows if r["score"] is None]
        if failures:
            note = "\n\n## Failed source attempts\n" + "\n".join(failures[-8:])
            db.source_failures = dict.fromkeys(range(islands), note)
    return db
