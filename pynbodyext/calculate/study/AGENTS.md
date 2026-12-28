# Detached studies

[简体中文](AGENTS.zh-CN.md) · [Framework](../AGENTS.md) · [Database contracts](../../database/REFERENCE.md#database-studies-adr-021)

[Definitions](definition.py) own ordered objects, labels and digests. Check [frozen studies](../../../tests/test_database_study.py).
[Tables](table.py) own detached cells, masks and portable serialization. Check [table round trips](../../../tests/test_study_table.py) and [timeline gaps](../../../tests/test_branch_study.py).

- `SavedResultRef` pins database, input, calculator and version. Verify [receipt reads](../../../tests/test_study_receipt_reads.py). Check both StudyCell.ref and recovery_ref.
- `SavedResultRef` also reaches [recording](../../viz/interactive/_recording.py), [light cones](../../analysis/lightcone.py) and [angular histories](../../analysis/histories/_angular.py) through values. Review serialization even when there is no direct import.
- `SavedResultRef` can pass through [visualization loading](../../viz/storage.py) to database reads.
  Exercise [partial loading](../../../tests/test_viz_storage.py), [light cones](../../../tests/test_lightcone.py) and [torques](../../../tests/test_torque_models.py) when the reference format changes.
- `TimelineView` keeps filtered, failed and unknown points distinct. Preserve units, successful nulls and coverage when comparing [redshifts](../../../tests/test_study_redshift.py).

Use `python -m pytest` with the linked modules. Keep this package loadable without database bindings.
