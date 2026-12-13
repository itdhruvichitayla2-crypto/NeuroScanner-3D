
from pathlib import Path
from datetime import datetime, timezone
import csv
import shutil

BASE_DIR = Path(__file__).resolve().parent

INCOMING_ROOT = BASE_DIR / "incoming_masks"
APPROVED_ROOT = BASE_DIR / "approved_masks"

VALIDATION_REPORT = BASE_DIR / "annotation_validation_report.csv"
AUDIT_REPORT = BASE_DIR / "reviewer_audit.csv"

CLASSES = {
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
}


def read_candidates():
    if not VALIDATION_REPORT.exists():
        print("Validation report not found.")
        print("Run validate_annotations.py first.")
        return []

    candidates = []

    with open(
        VALIDATION_REPORT,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            if row.get("validation_status") != "STRUCTURALLY_VALID":
                continue

            category = row.get("category", "")
            mask_name = row.get("mask", "")

            if category not in CLASSES:
                continue

            if Path(mask_name).name != mask_name:
                continue

            if not mask_name.lower().endswith("_mask.png"):
                continue

            source = INCOMING_ROOT / category / mask_name

            if not source.is_file():
                continue

            candidates.append({
                "category": category,
                "image": row.get("image", ""),
                "mask": mask_name,
                "source": source
            })

    return candidates


def write_audit(record):
    file_exists = AUDIT_REPORT.exists()

    fields = [
        "timestamp_utc",
        "reviewer",
        "reviewer_role",
        "category",
        "image",
        "mask",
        "decision",
        "destination",
        "review_confirmation"
    ]

    with open(
        AUDIT_REPORT,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)

        if not file_exists:
            writer.writeheader()

        writer.writerow(record)


def main():
    print("\n========== NEUROSCAN REVIEWER APPROVAL ==========")

    candidates = read_candidates()

    if not candidates:
        print("\nNo structurally valid incoming annotations found.")
        print("No files were approved or copied.")
        print("Add reviewer-supplied masks and run validation first.")
        return

    reviewer = input("\nReviewer full name or approved reviewer ID: ").strip()

    if not reviewer:
        print("Reviewer identity is required.")
        return

    reviewer_role = input("Reviewer qualification/role: ").strip()

    if not reviewer_role:
        print("Reviewer role is required.")
        return

    print("\nOnly the qualified reviewer should make decisions.")
    print("The reviewer must inspect the MRI and its reference mask")
    print("using the applicable annotation protocol.")

    confirmation = input(
        "\nType REVIEWER_CONFIRMS to continue: "
    ).strip()

    if confirmation != "REVIEWER_CONFIRMS":
        print("Review session cancelled.")
        return

    print("\nCandidates:", len(candidates))

    for index, item in enumerate(candidates, start=1):
        print("\n--------------------------------")
        print(f"Annotation {index}/{len(candidates)}")
        print("Category:", item["category"])
        print("MRI image:", item["image"])
        print("Mask:", item["mask"])
        print("Technical validation: PASSED")
        print("Annotation accuracy: NOT established")

        decision = input(
            "Decision [A=Approve, R=Reject, S=Skip]: "
        ).strip().upper()

        if decision not in {"A", "R", "S"}:
            print("Invalid decision. Treating as skipped.")
            decision = "S"

        destination = ""

        if decision == "A":
            destination_folder = APPROVED_ROOT / item["category"]
            destination_folder.mkdir(parents=True, exist_ok=True)

            destination_path = destination_folder / item["mask"]

            if destination_path.exists():
                print("Destination already exists. Not overwriting.")
                decision_name = "APPROVAL_BLOCKED"
            else:
                shutil.copy2(item["source"], destination_path)
                destination = str(destination_path)
                decision_name = "APPROVED"
                print("Approved copy created.")

        elif decision == "R":
            decision_name = "REJECTED"
            print("Annotation rejected. Source file unchanged.")

        else:
            decision_name = "PENDING"
            print("Annotation skipped. Source file unchanged.")

        write_audit({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "reviewer": reviewer,
            "reviewer_role": reviewer_role,
            "category": item["category"],
            "image": item["image"],
            "mask": item["mask"],
            "decision": decision_name,
            "destination": destination,
            "review_confirmation": "REVIEWER_CONFIRMS"
        })

    print("\n========== REVIEW SESSION COMPLETE ==========")
    print("Audit log:", AUDIT_REPORT)
    print("Incoming masks were not deleted.")
    print("Approval copies were created only after explicit approval.")
    print("Review decisions do not independently establish clinical validity.")


if __name__ == "__main__":
    main()
