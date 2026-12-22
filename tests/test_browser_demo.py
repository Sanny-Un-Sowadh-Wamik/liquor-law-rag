import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo"))

import app  # noqa: E402


def test_browser_data_tool_answers_counts_from_the_csv(tmp_path):
    csv = tmp_path / "licences.csv"
    csv.write_text(
        "licence_num,suburb,postcode,council,max_capacity,trades_after_11pm,category\n"
        '"",BRUNSWICK,3056,MERRI-BEK CITY COUNCIL,50,true,Packaged Liquor Licence\n'
        '"",BRUNSWICK,3056,MERRI-BEK CITY COUNCIL,,false,General Licence\n'
    )
    tool = app.CsvDataTool(csv, "November 2026")
    answer = tool.answer("How many packaged liquor licences are in Brunswick?")
    assert answer.ok and answer.value == 1
    assert answer.text == "As at November 2026, there are 1 current packaged liquor licences in Brunswick."
