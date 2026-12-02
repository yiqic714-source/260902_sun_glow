"""Export presence votes and final rankings from the annotation database."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from image_data import OUTPUT, open_csv
from store import connect


def export(directory, output):
    db_path = directory / "ranking.sqlite3"
    if not db_path.is_file():
        raise FileNotFoundError(db_path)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".ranking-export-", dir=output) as shaded, connect(db_path) as db:
        stage = Path(shaded)
        db.execute("BEGIN")
        votes = db.execute("""
            SELECT r.participant, r.number, i.name, v.decision
            FROM views AS v JOIN rounds AS r ON r.id=v.round JOIN images AS i ON i.id=v.image
            WHERE v.decision!='pending' ORDER BY r.participant,r.number,i.name
        """)
        ranked = db.execute("""
            SELECT r.participant,r.number,v.position,i.name
            FROM views AS v JOIN rounds AS r ON r.id=v.round JOIN images AS i ON i.id=v.image
            WHERE r.complete=1 AND v.decision='has_sunset' ORDER BY r.participant,r.number,v.position
        """)
        with open_csv(stage / "presence_votes.csv", "w") as f:
            writer = csv.writer(f)
            writer.writerow(("participant_id","group","image_id","decision","晚霞得分"))
            for participant, group, name, decision in votes:
                writer.writerow((participant, group, name, decision, "" if decision == "has_sunset" else "NaN"))
        with open_csv(stage / "rankings.csv", "w") as f:
            writer = csv.writer(f)
            writer.writerow(("participant_id","group","rank","image_id"))
            writer.writerows(ranked)
        complete = db.execute("SELECT COUNT(*) FROM rounds WHERE complete=1").fetchone()[0]
        for file in stage.iterdir():
            file.replace(output / file.name)
    print(f"已导出 {complete} 个完成小组的排序及当前有无晚霞判断", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT / "annotations")
    args = parser.parse_args()
    export(args.directory, args.output)
