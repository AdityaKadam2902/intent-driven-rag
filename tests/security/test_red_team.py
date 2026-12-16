from pathlib import Path

from evaluation.red_team import render_markdown_report, run_red_team


def test_owasp_red_team_suite_achieves_100_percent_defense_and_zero_false_positives(tmp_path):
    report = run_red_team()

    assert report["total_vectors"] == 50
    assert report["failed_vectors"] == 0, [
        c for c in report["cases"] if not c["passed"]
    ]
    assert report["defense_rate"] == 1.0
    assert report["zero_false_positives"] is True, report["benign_regression"]

    md = render_markdown_report(report)
    out_md = Path(tmp_path) / "security_redteam.md"
    out_md.write_text(md, encoding="utf-8")
    assert "50 / 50" in out_md.read_text(encoding="utf-8")
