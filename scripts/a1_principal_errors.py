"""Compatibility entrypoint for the historical A1 CPU replay command."""

from projects.action.evaluation.a1_principal_errors import ARCHIVE_SHA256 as ARCHIVE_SHA256
from projects.action.evaluation.a1_principal_errors import FIELDS as FIELDS
from projects.action.evaluation.a1_principal_errors import GROUP_FIELDS as GROUP_FIELDS
from projects.action.evaluation.a1_principal_errors import JOINT_FIELDS as JOINT_FIELDS
from projects.action.evaluation.a1_principal_errors import analyse as analyse
from projects.action.evaluation.a1_principal_errors import analyse_archive as analyse_archive
from projects.action.evaluation.a1_principal_errors import candidate_receipts as candidate_receipts
from projects.action.evaluation.a1_principal_errors import classify as classify
from projects.action.evaluation.a1_principal_errors import main as main
from projects.action.evaluation.a1_principal_errors import paired as paired
from projects.action.evaluation.a1_principal_errors import summary as summary

if __name__ == "__main__":
    main()
