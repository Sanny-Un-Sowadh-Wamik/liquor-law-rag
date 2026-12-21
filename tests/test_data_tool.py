import duckdb
import pytest

from liquorrag.data_tool import DataTool


@pytest.fixture
def tool(tmp_path):
    con = duckdb.connect()
    con.sql("""create table d as select * from (values
      ('1','BRUNSWICK','3056','MERRI-BEK CITY COUNCIL',200,true,true,1,'2026-01-01'::date),
      ('2','BRUNSWICK','3056','MERRI-BEK CITY COUNCIL',100,false,true,1,'2026-01-01'::date),
      ('6','BRUNSWICK','3056','MERRI-BEK CITY COUNCIL',50,false,true,3,'2026-01-01'::date),
      ('3','FITZROY','3065','YARRA CITY COUNCIL',50,true,true,2,'2026-01-01'::date),
      ('4','FITZROY','3065','YARRA CITY COUNCIL',null,false,true,3,'2026-01-01'::date),
      ('5','OLDVILLE','3000','MELBOURNE CITY COUNCIL',10,false,false,1,'2026-01-01'::date))
      t(licence_num,suburb,postcode,council,max_capacity,trades_after_11pm,is_current,category_key,valid_from)""")
    con.sql(
        "create table c as select * from (values (1,'Packaged Liquor Licence'),(2,'General Licence'),(3,'BYO Permit')) t(category_key,category)"
    )
    con.sql("create table f as select * from (values ('2026-11-01'::date)) t(snapshot_month)")
    for n in ("d", "c", "f"):
        con.sql(
            f"copy {n} to '{tmp_path}/{ {'d': 'dim_licence', 'c': 'dim_category', 'f': 'fact_licence_snapshot'}[n] }.parquet' (format parquet)"
        )
    return DataTool(tmp_path)


def test_counts_use_only_current_licences_and_parameterised_filters(tool):
    assert tool.answer("How many packaged liquor licences are in Brunswick?").value == 2
    assert tool.answer("How many licences are in Brunswick?").value == 3
    assert tool.answer("How many licences are there in postcode 3000?").value == 0  # OLDVILLE licence is not current
    assert tool.answer("How many BYO permits are there in Victoria?").value == 2


def test_top_and_capacity_and_late_flag(tool):
    t = tool.answer("Which suburb has the most licences?")
    assert t.ok and "Brunswick".upper() in t.text.upper() and t.value[0] == ("BRUNSWICK", 3)
    assert tool.answer("What is the combined patron capacity of packaged liquor licences in Brunswick?").value == 300
    assert tool.answer("How many liquor licences in Brunswick trade after 11 pm?").value == 1


def test_scope_guard_blocks_historical_and_unscoped_questions(tool):
    assert not tool.has_scope("How many licences did Liquor Control Victoria cancel in 2019?")
    assert not tool.has_scope("How many licences are there?")
    assert tool.has_scope("How many licences are in Brunswick?")


def test_no_sql_injection_through_entity_text(tool):
    r = tool.answer("How many licences in Brunswick'; drop table cur; --?")
    assert tool.con.sql("select count(*) from cur").fetchone()[0] == 5 and r.ok
